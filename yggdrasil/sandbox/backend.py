"""``SandboxdWorkspace``: a pydantic-ai workspace backend over one sandboxd (gRPC exec + REST files).

Commands run through ``ProcessService.Execute``. File contents move over REST; path checks and metadata (stat,
realpath) run as small POSIX shell scripts through ``Execute``, so they follow the command user's permissions and
POSIX symlink semantics exactly (sandboxd's atomic-rename PUT ignores file permissions).

The backend never talks to Kubernetes: a ``WorkspaceResolver`` (the manager's session, or a fixed one in
tests) finds or creates the sandbox on first use and tells whether it is gone after a connection failure.
"""

from __future__ import annotations

import asyncio
import json
import posixpath
import time
import urllib.parse
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Protocol

import anyio
import grpc
import httpx
from pydantic_ai.workspaces import (
    FileEntry,
    WorkspaceError,
    WorkspaceOutputLimitError,
    WorkspaceRef,
    WorkspaceTimeoutError,
    WorkspaceUnavailableError,
)

from yggdrasil.core.log import LOGGER
from yggdrasil.core.settings import ToolSettings
from yggdrasil.sandbox._proto import process_pb2
from yggdrasil.sandbox.errors import SandboxError, SandboxToolError

PROVIDER = "sandboxd"
DEFAULT_ROOT = "/workspace"
REST_PORT = 8080
GRPC_PORT = 9090
YGG = "/opt/ygg/ygg"
"""The in-sandbox helper (``sandbox/lib/ygg``)."""

GRPC_MAX_MESSAGE = 64 * 1024 * 1024
"""Raised from gRPC's 4 MiB default: ``Execute`` returns a whole file read (``cat``) in one message."""
READ_MAX_BYTES = 32 * 1024 * 1024
"""The largest file ``read_bytes`` takes: it lands whole in this process, which serves every group, and a reader that
wants a slice still gets the whole file first (pydantic-ai's file tools). The owner's number, 2026-12-11."""
_INLINE_READ_BYTES = 4 * 1024 * 1024
"""Files up to this size are read with ``cat`` in the probe command itself; larger ones stream over REST."""
_INTERNAL_TIMEOUT = 60.0
"""Deadline of the backend's own helper commands (path checks)."""
_RETRY_DELAYS = (0.5, 1.0, 2.0, 4.0)
"""Back-off between attempts while sandboxd is unreachable (e.g. its container is restarting)."""

# Exit codes of the helper scripts: 100 + the Linux errno, as pydantic-ai's shell filesystem uses, outside the
# small codes the utilities return themselves.
_EXIT_NOT_FOUND = 102
_EXIT_PERMISSION = 113
_EXIT_NOT_DIRECTORY = 120
_EXIT_IS_DIRECTORY = 121
_EXIT_NOT_REGULAR = 122
_EXIT_LARGE = 99
_EXIT_TOO_LARGE = 98

_CHECK_PARENTS = (
    'while [ "$parent" != / ]; do '
    f'if [ -e "$parent" ] && [ ! -d "$parent" ]; then exit {_EXIT_NOT_DIRECTORY}; fi; '
    f'if [ -d "$parent" ]; then [ -w "$parent" ] || exit {_EXIT_PERMISSION}; break; fi; '
    'parent=${parent%/*}; [ -n "$parent" ] || parent=/; done; '
)
# $2: the size above which nothing is read (the size is printed).
_SCRIPT_READ = (
    f'if [ -d "$1" ]; then exit {_EXIT_IS_DIRECTORY}; fi; [ -e "$1" ] || exit {_EXIT_NOT_FOUND}; '
    f'[ -f "$1" ] || exit {_EXIT_NOT_REGULAR}; [ -r "$1" ] || exit {_EXIT_PERMISSION}; '
    f'size=$(wc -c <"$1"); if [ "$size" -gt "$2" ]; then echo "$size"; exit {_EXIT_TOO_LARGE}; fi; '
    f'if [ "$size" -le {_INLINE_READ_BYTES} ]; then exec cat -- "$1"; fi; '
    f"exit {_EXIT_LARGE}"
)
_SCRIPT_WRITE_CHECK = (
    f'if [ -d "$1" ]; then exit {_EXIT_IS_DIRECTORY}; fi; '
    f'parent="${{1%/*}}"; [ -n "$parent" ] || parent=/; {_CHECK_PARENTS}'
    f'if [ -e "$1" ]; then [ -f "$1" ] || exit {_EXIT_NOT_REGULAR}; [ -w "$1" ] || exit {_EXIT_PERMISSION}; '
    'stat -L -c %a -- "$1"; fi'
)
_SCRIPT_STAT = f'[ -e "$1" ] || exit {_EXIT_NOT_FOUND}; if [ -d "$1" ]; then printf d; else stat -L -c %s -- "$1"; fi'
_SCRIPT_EXISTS = '[ -e "$1" ]'
# Like os.path.realpath(strict=False), in one round trip (adapted from pydantic-ai's shell filesystem): follow
# each symlink one level with readlink and walk its target in place, let `..` climb what is resolved so far,
# keep missing components as written, and give up following links after 40 (a loop keeps the rest as written).
_SCRIPT_REALPATH = (
    'rest="${1#/}"; resolved=; links=0; '
    'while [ -n "$rest" ]; do '
    'case "$rest" in */*) part="${rest%%/*}"; rest="${rest#*/}";; *) part="$rest"; rest=;; esac; '
    'case "$part" in ""|.) ;; ..) resolved="${resolved%/*}";; *) '
    'if [ "$links" -lt 40 ] && [ -L "$resolved/$part" ]; then '
    "links=$((links + 1)); "
    'target=$(readlink -n -- "$resolved/$part" && printf x) || exit 1; target="${target%x}"; '
    'case "$target" in /*) resolved=;; esac; rest="$target/$rest"; '
    'else resolved="$resolved/$part"; fi;; esac; done; '
    'printf %s "${resolved:-/}"'
)


@dataclass(frozen=True)
class Endpoint:
    """Where one sandboxd listens."""

    rest_url: str
    grpc_target: str

    @classmethod
    def for_pod(cls, ip: str) -> Endpoint:
        host = f"[{ip}]" if ":" in ip else ip
        return cls(rest_url=f"http://{host}:{REST_PORT}", grpc_target=f"{host}:{GRPC_PORT}")


@dataclass(frozen=True)
class Attachment:
    """What a resolver hands back on first use: the workspace's identity and endpoint, plus a one-off notice for the
    model (e.g. that the group's previous workspace expired and this one is new)."""

    ref: WorkspaceRef
    endpoint: Endpoint
    notice: str | None = None


class WorkspaceResolver(Protocol):
    async def acquire(self, ref: WorkspaceRef | None) -> Attachment:
        """Attach to ``ref`` (raise ``WorkspaceUnavailableError`` when it is gone, never replace it), or with no
        ref provide a workspace (attach or create)."""
        ...

    async def refresh(self, ref: WorkspaceRef) -> Endpoint | None:
        """After a connection failure: the current endpoint, or ``None`` when the environment is really gone.
        Errors mean "unknown" and are treated as transient."""
        ...

    async def touch(self, ref: WorkspaceRef) -> None:
        """Called before every operation once attached; keeps the environment alive while a run uses it. Must be
        cheap when there is nothing to do (it is the resolver's job to throttle). Errors are logged and ignored."""
        ...


class StaticResolver:
    """A resolver for one known sandboxd (tests, and the manager's read-only views of a mapped workspace)."""

    def __init__(
        self,
        endpoint: Endpoint,
        workspace_id: str,
        *,
        alive: Callable[[], Awaitable[bool]] | None = None,
    ) -> None:
        self._endpoint = endpoint
        self._id = workspace_id
        self._alive = alive

    async def acquire(self, ref: WorkspaceRef | None) -> Attachment:
        mine = WorkspaceRef(provider=PROVIDER, id=self._id)
        if ref is not None and ref != mine:
            raise WorkspaceUnavailableError(f"unknown sandboxd workspace {ref.id!r}")
        return Attachment(mine, self._endpoint)

    async def refresh(self, ref: WorkspaceRef) -> Endpoint | None:
        if self._alive is not None and not await self._alive():
            return None
        return self._endpoint

    async def touch(self, ref: WorkspaceRef) -> None:
        return None


@dataclass
class CommandBudget:
    """What one invocation's commands have used of the limits in ``cfg``."""

    cfg: ToolSettings
    commands: int = 0
    seconds: float = 0.0

    def admit(self, timeout: float) -> tuple[float, str | None]:
        """Count one command and return its effective timeout plus the note to append if that timeout
        was cut short; raise ``SandboxToolError`` when the invocation's budget is spent."""
        cfg = self.cfg
        if self.commands >= cfg.sandbox_max_commands:
            raise SandboxToolError(
                f"本次请求的工作区命令次数已达上限（{cfg.sandbox_max_commands} 条），不能再执行命令；"
                "请根据已有结果直接回答。"
            )
        remaining = cfg.sandbox_invocation_s - self.seconds
        if remaining < 1:
            raise SandboxToolError(
                f"本次请求的工作区命令总时长已用完（{cfg.sandbox_invocation_s} 秒），不能再执行命令；"
                "请根据已有结果直接回答。"
            )
        self.commands += 1
        note = None
        if timeout > cfg.sandbox_command_max_s:
            timeout = cfg.sandbox_command_max_s
            note = f"[工作区] 单条命令最长只能运行 {timeout} 秒，超时按这个算。"
        if timeout > remaining:
            timeout = remaining
            note = f"[工作区] 本次请求的命令总时长只剩 {remaining:.0f} 秒，超时按剩余时间算。"
        return timeout, note


class ExecResult(NamedTuple):
    """A helper command's exit code and raw output (``SandboxdWorkspace.exec``)."""

    exit_code: int
    stdout: bytes
    stderr: bytes


@dataclass
class Connection:
    """The gRPC channel and REST client of one sandboxd endpoint."""

    endpoint: Endpoint
    channel: grpc.aio.Channel
    execute: grpc.aio.UnaryUnaryMultiCallable
    http: httpx.AsyncClient
    closed: bool = field(default=False)

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        await self.http.aclose()
        await self.channel.close()


class _Transient(Exception):
    """sandboxd did not answer; the operation never reached it (safe to retry)."""


_READY_WAIT = 5.0
"""How long a run-once command waits for the gRPC connection to be ready before each (re)try."""
UNKNOWN_OUTCOME = "命令发出后沙箱服务断开了，结果未知（可能已经执行）；先检查一下再决定要不要重试。"


def rest_path(root: str, path: str) -> str | None:
    """The sandboxd REST path (relative to its root, percent-encoded) for absolute ``path``, or ``None`` when
    ``path`` lies outside ``root`` (sandboxd would re-root it instead of reaching it)."""
    norm = posixpath.normpath(path)
    if norm == root:
        rel = ""
    elif norm.startswith(root.rstrip("/") + "/"):
        rel = norm[len(root.rstrip("/")) + 1 :]
    else:
        return None
    return urllib.parse.quote(rel.encode("utf-8", "surrogateescape"), safe="/")


def _absolute(path: str) -> str:
    if not isinstance(path, str) or not posixpath.isabs(path):
        raise ValueError(f"workspace paths must be absolute POSIX paths, got {path!r}")
    if "\x00" in path:
        raise ValueError("paths must not contain NUL bytes")
    return path


def _decode(data: bytes | bytearray) -> str:
    return bytes(data).decode("utf-8", errors="replace")


def _too_large(path: str, limit: int, size: str) -> WorkspaceError:
    """What the model is told about a file over ``limit``; ``size`` is its byte count as text, when known."""
    has = f"有 {int(size) // (1024 * 1024)} MiB，" if size.isdigit() else ""
    return WorkspaceError(
        f"{path} {has}超过一次能读进来的 {limit // (1024 * 1024)} MiB：用 sh 里的 head、tail、sed 取要看的那一段，"
        "或者用 py 处理。"
    )


class SandboxdWorkspace:
    """pydantic-ai ``WorkspaceBackend`` + ``SupportsFilesystem`` + ``SupportsRealpath``.

    Lazy: the constructor does no I/O; the first operation asks the resolver for the sandbox. Model-issued commands
    (``admit``) are audit-logged and charged against the limits in ``cfg``; file operations are not.
    """

    def __init__(
        self,
        *,
        resolver: WorkspaceResolver,
        token: str,
        ref: WorkspaceRef | None = None,
        cfg: ToolSettings | None = None,
        audit: Mapping[str, Any] | None = None,
        connect: Callable[[Endpoint], Connection] | None = None,
    ) -> None:
        if ref is not None and ref.provider != PROVIDER:
            raise ValueError(f"not a sandboxd workspace ref: {ref!r}")
        self._resolver = resolver
        self._metadata = (("authorization", f"Bearer {token}"),)
        self._headers = {"Authorization": f"Bearer {token}"}
        self._ref = ref
        self._budget = CommandBudget(cfg or ToolSettings())
        self._audit = dict(audit or {})
        self._conn: Connection | None = None
        self._acquiring: asyncio.Task[Connection] | None = None
        self._notice: str | None = None
        self._gone = False
        # Opens the connection to an endpoint (sandboxd's gRPC and REST ports; tests pass fakes).
        self._connect = connect or self._dial

    # --- lifecycle -------------------------------------------------------------------------------------

    @property
    def ref(self) -> WorkspaceRef | None:
        return self._ref

    async def admit(self, timeout: float) -> tuple[float, str | None]:  # noqa: ASYNC109 - a budget
        """Attach, then count one model-issued command (``sh`` / ``py``) against the invocation budget: its
        effective timeout and the note to show when that was cut short. Run it with ``exec(..., audit=...)``."""
        await self._ensure()
        await self._touch()
        return self._budget.admit(timeout)

    def take_notice(self) -> str | None:
        """The one-off attach notice (e.g. the previous workspace expired), handed out once."""
        notice, self._notice = self._notice, None
        return notice

    async def working_dir(self) -> str:
        await self._ensure()
        return DEFAULT_ROOT

    async def _ensure(self) -> Connection:
        if self._conn is not None:
            return self._conn
        if self._gone:
            raise WorkspaceUnavailableError("工作区已失效（沙箱已不存在），里面的文件都没了。")
        task = self._acquiring
        if task is None:
            # Detached, so a caller cancelled mid-create cannot abandon a half-made workspace: the ref is still
            # recorded and later callers share the same acquisition.
            task = asyncio.create_task(self._acquire(), name="sandboxd-acquire")
            task.add_done_callback(lambda t: t.cancelled() or t.exception())
            self._acquiring = task
        await asyncio.wait([task])
        if task.cancelled() or task.exception() is not None:
            if self._acquiring is task:
                self._acquiring = None
        return task.result()

    async def _acquire(self) -> Connection:
        attachment = await self._resolver.acquire(self._ref)
        self._ref = attachment.ref
        self._notice = attachment.notice
        self._conn = self._connect(attachment.endpoint)
        return self._conn

    def _dial(self, endpoint: Endpoint) -> Connection:
        channel = grpc.aio.insecure_channel(
            endpoint.grpc_target,
            options=[
                ("grpc.max_receive_message_length", GRPC_MAX_MESSAGE),
                ("grpc.max_send_message_length", GRPC_MAX_MESSAGE),
            ],
        )
        execute = channel.unary_unary(
            "/process.v1.ProcessService/Execute",
            request_serializer=process_pb2.ExecuteRequest.SerializeToString,
            response_deserializer=process_pb2.ExecuteResponse.FromString,
        )
        http = httpx.AsyncClient(
            base_url=endpoint.rest_url, headers=self._headers, timeout=httpx.Timeout(120.0, connect=5.0)
        )
        return Connection(endpoint, channel, execute, http)

    async def _recover(self, conn: Connection, cause: BaseException) -> Connection:
        """After a connection failure: raise ``WorkspaceUnavailableError`` if the sandbox is gone, else return
        a connection to its (possibly new) endpoint."""
        assert self._ref is not None
        try:
            endpoint = await self._resolver.refresh(self._ref)
        except Exception:
            LOGGER.opt(exception=True).warning("sandbox refresh failed for {}", self._ref.id)
            return conn
        if endpoint is None:
            self._gone = True
            await self._drop_conn()
            raise WorkspaceUnavailableError("工作区已失效（沙箱已不存在），里面的文件都没了。") from cause
        if endpoint == conn.endpoint and not conn.closed:
            return conn
        await self._drop_conn()
        self._conn = self._connect(endpoint)
        return self._conn

    async def _drop_conn(self) -> None:
        conn, self._conn = self._conn, None
        if conn is not None:
            await conn.close()

    async def detach(self) -> None:
        """Forget the sandbox (after the manager destroyed it): the next operation acquires a new one."""
        await self._drop_conn()
        self._acquiring = None
        self._ref = None
        self._gone = False
        self._notice = None

    async def settle(self) -> None:
        """Wait for an acquisition still in flight (it outlives cancelled callers), without raising its error."""
        task = self._acquiring
        if task is not None and not task.done():
            await asyncio.wait([task])

    async def aclose(self) -> None:
        """Close connections; the sandbox itself is never destroyed here."""
        await self.settle()
        await self._drop_conn()

    async def _touch(self) -> None:
        if self._ref is None:
            return
        try:
            await self._resolver.touch(self._ref)
        except Exception:
            LOGGER.opt(exception=True).warning("sandbox touch failed for {}", self._ref.id)

    async def _with_retry[T](self, op: Callable[[Connection], Awaitable[T]], *, retry: bool = True) -> T:
        conn = await self._ensure()
        await self._touch()
        for delay in (*_RETRY_DELAYS, None) if retry else (None,):
            try:
                return await op(conn)
            except _Transient as e:
                conn = await self._recover(conn, e)
                if delay is None:
                    raise SandboxToolError("工作区暂时连不上（沙箱服务可能在重启），稍后再试。") from e
                LOGGER.warning("sandboxd unreachable ({}), retrying in {}s", e, delay)
                await anyio.sleep(delay)
        raise AssertionError("unreachable")

    # --- commands --------------------------------------------------------------------------------------

    @staticmethod
    def _rpc_error(e: grpc.aio.AioRpcError) -> Exception:
        code = e.code()
        if code == grpc.StatusCode.UNAUTHENTICATED:
            return SandboxToolError("沙箱拒绝了 bot 的访问令牌（配置错误），工作区暂时不能用。")
        if code == grpc.StatusCode.RESOURCE_EXHAUSTED:
            return WorkspaceOutputLimitError(f"sandboxd response too large: {e.details()}", limit=GRPC_MAX_MESSAGE)
        return WorkspaceError(f"sandboxd {code.name}: {e.details()}")

    def _log_command(self, command: str, outcome: str, elapsed: float) -> None:
        LOGGER.bind(
            audit="sandbox",
            action="run",
            workspace=self._ref.id if self._ref else None,
            exit_code=outcome,
            duration_s=round(elapsed, 3),
            command=command[:500],
            **self._audit,
        ).info("sandbox run exit={} in {:.1f}s: {}", outcome, elapsed, command[:200])

    async def exec(
        self,
        argv: Sequence[str],
        *,
        seconds: float = _INTERNAL_TIMEOUT,
        retry: bool = True,
        once: bool = False,
        audit: str | None = None,
    ) -> ExecResult:
        """Run a helper command and return raw bytes. ``retry=False`` fails fast while sandboxd is unreachable
        instead of backing off. ``once``: the command is not idempotent (starts a process, writes into a pipe), so
        it is only retried while the connection is not even established; once sent, a lost connection raises
        ``SandboxToolError`` (``UNKNOWN_OUTCOME``) instead of running it again. Not audited or charged to the
        budget unless ``audit`` (the command text to log) is given: model-issued commands admitted with
        ``admit`` pass it."""
        args = list(argv)

        async def op(conn: Connection) -> ExecResult:
            request = process_pb2.ExecuteRequest(config=process_pb2.ProcessConfig(command=args))
            if once:
                try:
                    await asyncio.wait_for(conn.channel.channel_ready(), _READY_WAIT)
                except TimeoutError as e:
                    raise _Transient("sandboxd not reachable") from e
            sent = time.monotonic()
            try:
                response = await conn.execute(request, metadata=self._metadata, timeout=seconds)
            except grpc.aio.AioRpcError as e:
                code = e.code()
                # At the deadline the call sometimes ends as CANCELLED (RST_STREAM from the server killing the command)
                # instead of DEADLINE_EXCEEDED; the server's deadline may fire marginally early.
                if code == grpc.StatusCode.CANCELLED and time.monotonic() - sent >= seconds - 0.25:
                    code = grpc.StatusCode.DEADLINE_EXCEEDED
                if code == grpc.StatusCode.UNAVAILABLE:
                    if once:
                        await self._recover(conn, e)  # WorkspaceUnavailableError when the sandbox is gone
                        raise SandboxToolError(UNKNOWN_OUTCOME) from e
                    raise _Transient(e.details() or "unavailable") from e
                if code == grpc.StatusCode.DEADLINE_EXCEEDED:
                    raise WorkspaceTimeoutError(f"workspace helper command timed out after {seconds:g}s") from e
                if code == grpc.StatusCode.NOT_FOUND:
                    return ExecResult(127, b"", (e.details() or "not found").encode())
                if code == grpc.StatusCode.PERMISSION_DENIED:
                    return ExecResult(126, b"", (e.details() or "permission denied").encode())
                raise self._rpc_error(e) from e
            return ExecResult(response.exit_code, response.stdout, response.stderr)

        if audit is None:
            return await self._with_retry(op, retry=retry)
        started = time.monotonic()
        outcome = "error"
        try:
            result = await self._with_retry(op, retry=retry)
            outcome = str(result.exit_code)
            return result
        except WorkspaceTimeoutError:
            outcome = "timeout"
            raise
        except BaseException as e:
            outcome = type(e).__name__
            raise
        finally:
            elapsed = time.monotonic() - started
            self._budget.seconds += elapsed
            self._log_command(audit, outcome, elapsed)

    async def ygg(
        self, *args: str, seconds: float = 30, once: bool = False, audit: str | None = None
    ) -> dict[str, Any]:
        """Run the in-sandbox helper with ``args`` (``once``, ``audit``: see ``exec``) and return the JSON object it
        prints as its last line; ``SandboxError`` with its stderr when it failed or printed something else."""
        result = await self.exec([YGG, *args], seconds=seconds, once=once, audit=audit)
        out = _decode(result.stdout).strip()
        if result.exit_code == 0 and out:
            try:
                data = json.loads(out.splitlines()[-1])
            except ValueError:
                data = None
            if isinstance(data, dict):
                return data
        detail = (_decode(result.stderr).strip() or out)[-1000:] or "没有输出"
        raise SandboxError(f"工作区的 {' '.join(args[:2])} 执行器出错（退出码 {result.exit_code}）：{detail}")

    async def _script(self, script: str, *args: str) -> ExecResult:
        return await self.exec(["/bin/sh", "-c", script, "sh", *args])

    @staticmethod
    def _raise_for(result: ExecResult, path: str, what: str) -> None:
        code = result.exit_code
        if code == 0:
            return
        if code == _EXIT_NOT_FOUND:
            raise FileNotFoundError(2, "No such file or directory", path)
        if code == _EXIT_NOT_DIRECTORY:
            raise NotADirectoryError(20, "Not a directory", path)
        if code == _EXIT_IS_DIRECTORY:
            raise IsADirectoryError(21, "Is a directory", path)
        if code == _EXIT_PERMISSION:
            raise PermissionError(13, "Permission denied", path)
        if code == _EXIT_NOT_REGULAR:
            raise OSError(f"not a regular file: {path!r}")
        detail = _decode(result.stderr).strip()[:300] or f"exit code {code}"
        raise WorkspaceError(f"could not {what} {path!r}: {detail}")

    # --- filesystem ------------------------------------------------------------------------------------

    async def read_bytes(self, path: str) -> bytes:
        """The whole file, up to ``READ_MAX_BYTES``; a larger one is refused before any of it is fetched."""
        path = _absolute(path)
        rel = rest_path(DEFAULT_ROOT, path)
        limit = READ_MAX_BYTES
        result = await self._script(_SCRIPT_READ, path, str(limit))
        if result.exit_code == 0:
            return result.stdout
        if result.exit_code == _EXIT_TOO_LARGE:
            raise _too_large(path, limit, _decode(result.stdout).strip())
        if result.exit_code != _EXIT_LARGE or rel is None:
            self._raise_for(result, path, "read")

        async def op(conn: Connection) -> bytes:
            try:
                async with conn.http.stream("GET", f"/v1/files/{rel}") as response:
                    if response.status_code >= 300:
                        await response.aread()
                        self._raise_http(response, path, "read")
                    chunks: list[bytes] = []
                    size = 0
                    async for chunk in response.aiter_bytes():
                        size += len(chunk)
                        if size > limit:  # it grew since the probe
                            raise _too_large(path, limit, "")
                        chunks.append(chunk)
                    return b"".join(chunks)
            except (httpx.ConnectError, httpx.ConnectTimeout) as e:
                raise _Transient(str(e)) from e
            except httpx.TransportError as e:
                raise WorkspaceError(f"reading {path!r} from sandboxd failed: {e!r}") from e

        return await self._with_retry(op)

    async def write_bytes(self, path: str, data: bytes) -> None:
        path = _absolute(path)
        rel = rest_path(DEFAULT_ROOT, path)
        if rel is None:
            raise PermissionError(13, f"只能写 {DEFAULT_ROOT} 下的文件", path)
        check = await self._script(_SCRIPT_WRITE_CHECK, path)
        self._raise_for(check, path, "write")
        mode = _decode(check.stdout).strip()
        params = {"mode": f"0{mode.zfill(3)[-3:]}"} if mode.isdigit() else None
        payload = bytes(data)

        async def op(conn: Connection) -> None:
            try:
                response = await conn.http.put(
                    f"/v1/files/{rel}",
                    params=params,
                    content=payload,
                    headers={"Content-Type": "application/octet-stream"},
                )
            except (httpx.ConnectError, httpx.ConnectTimeout) as e:
                raise _Transient(str(e)) from e
            except httpx.TransportError as e:
                raise WorkspaceError(f"writing {path!r} to sandboxd failed: {e!r}") from e
            self._raise_http(response, path, "write")

        await self._with_retry(op)

    @staticmethod
    def _raise_http(response: httpx.Response, path: str, what: str) -> None:
        status = response.status_code
        if status < 300:
            return
        if status == 404:
            raise FileNotFoundError(2, "No such file or directory", path)
        if status == 403:
            raise PermissionError(13, "Permission denied", path)
        if status == 401:
            raise SandboxToolError("沙箱拒绝了 bot 的访问令牌（配置错误），工作区暂时不能用。")
        if status == 400 and what == "write":
            raise IsADirectoryError(21, "Is a directory", path)
        raise WorkspaceError(f"could not {what} {path!r}: sandboxd HTTP {status} {response.text[:200]}")

    async def stat(self, path: str) -> FileEntry:
        path = _absolute(path)
        result = await self._script(_SCRIPT_STAT, path)
        self._raise_for(result, path, "stat")
        out = _decode(result.stdout).strip()
        name = posixpath.basename(posixpath.normpath(path))
        if out == "d":
            return FileEntry(name=name, path=path, is_dir=True, size=None)
        return FileEntry(name=name, path=path, is_dir=False, size=int(out) if out.isdigit() else None)

    async def _unused(self, path: str) -> Any:
        """pydantic-ai takes a backend for a file system only with all of ``SupportsFilesystem``'s methods; the file
        tools the bot enables (``agent.tools.sandbox``) never call these."""
        raise WorkspaceError(f"not supported in this workspace: {path!r}")

    list_dir = make_dir = remove = _unused

    async def exists(self, path: str) -> bool:
        path = _absolute(path)
        result = await self._script(_SCRIPT_EXISTS, path)
        if result.exit_code in (0, 1):
            return result.exit_code == 0
        raise WorkspaceError(f"could not check whether {path!r} exists (exit code {result.exit_code})")

    async def realpath(self, path: str) -> str:
        path = _absolute(path)
        result = await self._script(_SCRIPT_REALPATH, path)
        self._raise_for(result, path, "resolve")
        return result.stdout.decode("utf-8", errors="surrogateescape")
