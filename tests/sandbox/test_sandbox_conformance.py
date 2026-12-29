"""pydantic-ai's WorkspaceBackendSuite against a real sandboxd.

Point it at one with YGG_TEST_SANDBOXD_REST (e.g. http://127.0.0.1:18080), YGG_TEST_SANDBOXD_GRPC
(127.0.0.1:19090) and YGG_TEST_SANDBOXD_TOKEN (the raw token whose sha256 sandboxd was started with);
skipped when unset. CI starts the `sandboxd-test` target of sandbox/Dockerfile for this.

The suite marks its tests `anyio`. With this repo's pytest-asyncio auto mode, pytest-asyncio claims every
coroutine test first and runs it on the shared session loop, so the anyio marker is inert here (no double run);
`anyio_backend` is still pinned to asyncio for runs with pytest-asyncio disabled (`-p no:asyncio`).
"""

from collections.abc import AsyncIterator, Callable, Mapping, Sequence

import pytest
from pydantic_ai.workspaces import CommandResult, FileEntry, WorkspaceCommand, WorkspaceRef
from pydantic_ai.workspaces.conformance import WorkspaceBackendSuite
from pydantic_ai.workspaces.workspace import _ShellFilesystem  # pyright: ignore[reportPrivateUsage]

from tests.sandbox.helpers import HAVE_SANDBOXD, NO_SANDBOXD, SANDBOXD_TOKEN
from yggdrasil.sandbox.backend import Endpoint, SandboxdWorkspace, StaticResolver

pytestmark = pytest.mark.skipif(not HAVE_SANDBOXD, reason=NO_SANDBOXD)


class _WithCommands(SandboxdWorkspace):
    """The bot's backend plus what the suite sets its rules up with and the bot never uses: ``run`` over ``exec``, and
    the three file operations as pydantic-ai derives them from ``run``."""

    async def run(
        self,
        command: WorkspaceCommand,
        *,
        shell: bool = False,
        env: Mapping[str, str] | None = None,
        timeout: float | None = None,  # noqa: ASYNC109 - SupportsCommands protocol signature
    ) -> CommandResult:
        if isinstance(command, str) != shell:
            raise TypeError("a string command goes with shell=True, an argv sequence without")
        argv = ["/bin/bash", "-c", command] if isinstance(command, str) else command
        assignments = [f"{key}={value}" for key, value in (env or {}).items()]
        # The 120 s are a hang guard, not a limit under test: no rule needs a command to outlive them.
        result = await self.exec(
            ["/usr/bin/env", *assignments, "/bin/sh", "-c", 'exec "$@" </dev/null', "sh", *argv],
            seconds=timeout or 120.0,
            once=True,
        )
        return CommandResult(
            exit_code=result.exit_code,
            stdout=result.stdout.decode(errors="replace"),
            stderr=result.stderr.decode(errors="replace"),
        )

    async def list_dir(self, path: str) -> Sequence[FileEntry]:
        return await _ShellFilesystem(self).list_dir(path)

    async def make_dir(self, path: str) -> None:
        await _ShellFilesystem(self).make_dir(path)

    async def remove(self, path: str) -> None:
        await _ShellFilesystem(self).remove(path)


def _make(endpoint: Endpoint, ref: WorkspaceRef | None = None) -> _WithCommands:
    assert SANDBOXD_TOKEN
    return _WithCommands(resolver=StaticResolver(endpoint, "conformance"), token=SANDBOXD_TOKEN, ref=ref)


class TestSandboxdWorkspace(WorkspaceBackendSuite):
    @pytest.fixture(scope="session")
    def anyio_backend(self) -> str:
        return "asyncio"

    @pytest.fixture
    def can_detect_exit_with_inherited_output_pipes(self) -> bool:
        # sandboxd's Execute waits for the output pipes to close; the bot's helper (/opt/ygg) sends what its commands
        # print to files.
        return False

    @pytest.fixture
    async def backend(self, sandboxd: Endpoint) -> AsyncIterator[SandboxdWorkspace]:
        backend = _make(sandboxd)
        yield backend
        await backend.aclose()

    @pytest.fixture
    async def _made(self) -> AsyncIterator[list[SandboxdWorkspace]]:
        made: list[SandboxdWorkspace] = []
        yield made
        for backend in made:
            await backend.aclose()

    @pytest.fixture
    def fresh_backend(self, sandboxd: Endpoint, _made: list[SandboxdWorkspace]) -> Callable[[], SandboxdWorkspace]:
        # A fresh backend resolves the same sandboxd, as a group's second invocation does.
        def factory() -> SandboxdWorkspace:
            _made.append(backend := _make(sandboxd))
            return backend

        return factory

    @pytest.fixture
    def destructive_backend(self) -> None:
        # Destroy rules need a disposable sandbox per test (the cluster checks cover expiry); never destroy the
        # shared sandboxd the other rules run against.
        return None

    @pytest.fixture
    def attach_backend(
        self, sandboxd: Endpoint, _made: list[SandboxdWorkspace]
    ) -> Callable[[WorkspaceRef], SandboxdWorkspace]:
        def factory(ref: WorkspaceRef) -> SandboxdWorkspace:
            _made.append(backend := _make(sandboxd, ref))
            return backend

        return factory
