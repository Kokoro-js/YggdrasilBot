"""Background job files and processes inside a workspace, through ``/opt/ygg/ygg`` and small POSIX shell helpers:
what the runner (``yggdrasil.domain.jobs.runner``) starts, polls, stops and reads jobs with."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from yggdrasil.sandbox.backend import SandboxdWorkspace
from yggdrasil.sandbox.errors import SandboxError

# The same rules as ``clean`` of the in-sandbox helper (sandbox/lib/ygg/_common.py), which ``sh`` and ``py`` use.
_ANSI = re.compile(
    r"\x1b\[[0-?]*[ -/]*[@-~]"
    r"|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)?"
    r"|\x1b[PX^_][^\x1b]*(?:\x1b\\)?"
    r"|\x1b[ -/]*[0-~]"
    r"|[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]"
)

# $1 job dir: prints its exit file, if there is one. Exit 3: the dir is gone. A supervisor that is gone without an
# exit file was SIGKILLed (no chance to write it): reported as signal 9.
_POLL_SCRIPT = (
    '[ -d "$1" ] || exit 3; '
    'if [ -f "$1/exit" ]; then cat -- "$1/exit"; '
    'else p=$(cat -- "$1/pid" 2>/dev/null); '
    'if [ -n "$p" ] && ! kill -0 "$p" 2>/dev/null; then '
    'if [ -f "$1/exit" ]; then cat -- "$1/exit"; else printf \'{"exit":null,"signal":9}\'; fi; fi; fi; '
    "exit 0"
)
# $1 file, $2 head bytes, $3 tail bytes: "<size>\n" + head + tail (the tail never overlaps the head).
_OUTPUT_SCRIPT = (
    '[ -f "$1" ] || { printf "0\\n"; exit 0; }; s=$(stat -c %s -- "$1"); printf "%s\\n" "$s"; '
    'head -c "$2" -- "$1"; r=$((s - $2)); [ "$r" -gt "$3" ] && r=$3; '
    '[ "$r" -gt 0 ] && tail -c "$r" -- "$1"; exit 0'
)


def clean_output(raw: bytes) -> str:
    """Terminal output as plain text: UTF-8 with replacement, escapes and control characters stripped (Postgres
    rejects NUL), ``\\r`` progress bars collapsed to their last state."""
    text = _ANSI.sub("", raw.decode("utf-8", errors="replace")).replace("\r\n", "\n")
    return "\n".join(
        next((part for part in reversed(line.split("\r")) if part), "") if "\r" in line else line
        for line in text.split("\n")
    )


@dataclass(frozen=True)
class ExitInfo:
    exit: int | None
    signal: int | None


@dataclass(frozen=True)
class Poll:
    """One look at a job directory: ``gone`` when the directory itself is missing (workspace replaced)."""

    gone: bool
    exit: ExitInfo | None


@dataclass(frozen=True)
class Output:
    text: str
    size: int


class JobOps:
    """The files and processes of the job in ``directory``, through ``/opt/ygg/ygg`` and small shell helpers."""

    def __init__(self, backend: SandboxdWorkspace, directory: str) -> None:
        self._b = backend
        self._dir = directory

    async def write(self, path: str, data: bytes) -> None:
        await self._b.write_bytes(path, data)

    async def start(self) -> int:
        return int((await self._b.ygg("sh", "start", self._dir, once=True))["pid"])

    async def kill(self) -> None:
        await self._b.ygg("proc", "kill", self._dir, seconds=20)

    async def poll(self) -> Poll:
        result = await self._b.exec(["/bin/sh", "-c", _POLL_SCRIPT, "sh", self._dir], seconds=30)
        if result.exit_code == 3:
            return Poll(gone=True, exit=None)
        if result.exit_code != 0:
            raise SandboxError(f"读任务状态失败：{result.stderr.decode('utf-8', 'replace')[:300]}")
        return Poll(gone=False, exit=_parse_exit(result.stdout))

    async def output(self, path: str, *, head: int, tail: int) -> Output:
        result = await self._b.exec(["/bin/sh", "-c", _OUTPUT_SCRIPT, "sh", path, str(head), str(tail)], seconds=30)
        first, _, rest = result.stdout.partition(b"\n")
        size = int(first) if first.strip().isdigit() else 0
        head_bytes = rest[: min(head, size)]
        tail_bytes = rest[min(head, size) :]
        text = clean_output(head_bytes)
        if tail_bytes:
            gap = size - len(head_bytes) - len(tail_bytes)
            text += f"\n…（中间省略 {gap} 字节）…\n" if size > head + tail else ""
            text += clean_output(tail_bytes)
        return Output(text=text, size=size)


def _parse_exit(raw: bytes) -> ExitInfo | None:
    raw = raw.strip()
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return ExitInfo(exit=None, signal=None)
    code, sig = data.get("exit"), data.get("signal")
    return ExitInfo(exit=code if isinstance(code, int) else None, signal=sig if isinstance(sig, int) else None)
