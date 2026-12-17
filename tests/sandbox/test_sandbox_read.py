"""``SandboxdWorkspace.read_bytes``: a file lands whole in the bot, which serves every group, so it has a ceiling."""

from typing import Any

import httpx
import pytest
from pydantic_ai.workspaces import WorkspaceError

from tests.sandbox.helpers import Executed, direct_workspace
from yggdrasil.sandbox import backend

LIMIT = 1024


class Probe:
    """sandboxd answering the read probe: ``exit_code`` and what it printed."""

    def __init__(self, exit_code: int, stdout: bytes = b"") -> None:
        self.answer = Executed(exit_code, stdout)
        self.limits: list[str] = []

    async def Execute(self, request: Any, **_: Any) -> Executed:
        self.limits.append(list(request.config.command)[-1])
        return self.answer


@pytest.fixture(autouse=True)
def small_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend, "READ_MAX_BYTES", LIMIT)


async def test_a_file_over_the_limit_is_refused_before_any_of_it_is_fetched() -> None:
    fetched: list[str] = []

    def rest(request: httpx.Request) -> httpx.Response:
        fetched.append(request.url.path)
        return httpx.Response(200, content=b"x" * 10)

    probe = Probe(98, str(700 * 1024 * 1024).encode() + b"\n")  # the probe found 700 MiB
    ws = direct_workspace(probe, rest=rest)

    with pytest.raises(WorkspaceError, match="700 MiB") as refused:
        await ws.read_bytes("/workspace/video.mp4")

    assert "sh" in str(refused.value)  # the model is told how to read part of it instead
    assert probe.limits == [str(LIMIT)]  # the probe was asked with the limit
    assert fetched == []


async def test_a_file_that_grew_past_the_limit_while_it_was_read_is_cut_off() -> None:
    sent = b"x" * (LIMIT * 8)
    ws = direct_workspace(Probe(99), rest=lambda _request: httpx.Response(200, content=sent))  # 99: fetch over REST

    with pytest.raises(WorkspaceError, match="超过"):
        await ws.read_bytes("/workspace/growing.log")


async def test_a_file_within_the_limit_is_read_whole() -> None:
    inline = direct_workspace(Probe(0, b"small"))
    assert await inline.read_bytes("/workspace/a.txt") == b"small"

    body = b"y" * LIMIT
    streamed = direct_workspace(Probe(99), rest=lambda _request: httpx.Response(200, content=body))
    assert await streamed.read_bytes("/workspace/b.bin") == body
