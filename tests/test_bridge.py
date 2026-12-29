"""The tool bridge: workspace code calling the bot's tools and fetching chat attachments."""

import asyncio
import json
import logging
import socket
import time
from collections.abc import AsyncIterator, Callable
from types import SimpleNamespace
from typing import Any

import fakeredis
import httpx
import pytest

from tests.support.agent import run_ctx
from tests.support.files import colors, png
from tests.support.jobs import job
from tests.support.qq import FakeQQ
from yggdrasil.core.config import APP_CONFIG
from yggdrasil.core.runtime import Snapshot
from yggdrasil.core.schema import BotReply, Section
from yggdrasil.core.settings import Settings
from yggdrasil.domain import media as media_mod
from yggdrasil.domain.transcript.capture import ToolRecord, TranscriptRecorder, entries
from yggdrasil.domain.transcript.schema import Entry
from yggdrasil.llm.registry import GeneratedImages
from yggdrasil.qq import client as qq_client
from yggdrasil.runs.agent import bridge, bridge_http
from yggdrasil.runs.agent.deps import Handles
from yggdrasil.runs.agent.tools import attachments, images
from yggdrasil.runs.agent.tools.sandbox import sh
from yggdrasil.sandbox import grants
from yggdrasil.sandbox.backend import ExecResult, SandboxdWorkspace
from yggdrasil.sandbox.state import job_key
from yggdrasil.tools.web import fetch
from yggdrasil.tools.web.model import ImageLink

GROUP = 10001
URL = "http://bridge.test"
PICTURE = "https://img.example.com/cat.png"


@pytest.fixture(autouse=True)
def runtime(snapshot: Callable[..., Snapshot], monkeypatch: pytest.MonkeyPatch) -> FakeQQ:
    snapshot()
    qq = FakeQQ()
    monkeypatch.setattr(qq_client, "connected", lambda: qq)

    async def read(url: str, **_: Any) -> Any:
        raise ImageLink(url)  # read_url registers the picture as an img#N handle

    monkeypatch.setattr(fetch, "read_url", read)
    return qq


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=bridge_http.APP), base_url=URL) as c:
        yield c


async def _token(job_id: str = "job1", tools: tuple[str, ...] = ("read_url", "view_image"), limit: int = 30) -> str:
    scope = grants.ToolScope(tools, 20002, "inv-1", limit)
    return await grants.issue_token(group_id=GROUP, job_id=job_id, ttl_s=600, scope=scope)


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def test_token_lifecycle(fake_redis: fakeredis.FakeAsyncRedis) -> None:
    token = await _token()
    grant = await grants.authenticate(token)
    assert grant is not None
    assert (grant.group_id, grant.job_id, grant.scope.tools) == (GROUP, "job1", ("read_url", "view_image"))
    # Only the hash is stored, and it expires with the grant.
    keys = await fake_redis.keys("ygg:relay:*")
    values = [await fake_redis.get(k) for k in keys]
    assert all(token not in str(v) for v in [*keys, *values])
    assert 0 < await fake_redis.ttl(grants.token_key(grants.digest(token))) <= 600

    reissued = await _token()
    assert await grants.authenticate(token) is None  # the job's previous token stops working
    assert await grants.authenticate(reissued) is not None

    await grants.revoke_token("job1")
    assert await grants.authenticate(reissued) is None
    assert await fake_redis.keys("ygg:relay:*") == []
    await grants.revoke_token("job1")  # idempotent


async def test_an_expired_token_is_rejected(fake_redis: fakeredis.FakeAsyncRedis) -> None:
    token = await _token()
    key = grants.token_key(grants.digest(token))
    data = json.loads(await fake_redis.get(key) or "{}")
    await fake_redis.set(key, json.dumps({**data, "expires_at": data["expires_at"] - 3600}))
    assert await grants.authenticate(token) is None


@pytest.fixture
def port(monkeypatch: pytest.MonkeyPatch) -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        free = s.getsockname()[1]
    monkeypatch.setattr(APP_CONFIG, "bridge_url", "http://10.0.0.1:8090/")
    monkeypatch.setattr(APP_CONFIG, "bridge_port", free)
    monkeypatch.setattr(APP_CONFIG, "host", "127.0.0.1")
    return free


async def test_the_server_leaves_shared_logging_alone(port: int) -> None:
    sentinel = logging.NullHandler()
    access = logging.getLogger("uvicorn.access")
    access.addHandler(sentinel)
    loggers = [logging.getLogger(n) for n in ("uvicorn", "uvicorn.access", "uvicorn.error", "uvicorn.asgi")]
    before = [(lg.handlers[:], lg.propagate, lg.level, lg.filters[:]) for lg in loggers]
    try:
        assert grants.bridge_url() is None  # configured but not serving yet
        await bridge_http.start_bridge()
        assert grants.bridge_url() == "http://10.0.0.1:8090"
        async with httpx.AsyncClient() as http:
            assert (await http.get(f"http://127.0.0.1:{port}/v1/tools")).status_code == 401
        assert [(lg.handlers[:], lg.propagate, lg.level, lg.filters[:]) for lg in loggers] == before
    finally:
        await bridge_http.stop_bridge()
        access.removeHandler(sentinel)
    assert grants.bridge_url() is None


async def test_a_server_that_cannot_bind_stays_off(port: int) -> None:
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", port))
        taken.listen()
        await bridge_http.start_bridge()  # logs, doesn't raise or exit
        assert grants.bridge_url() is None


async def test_refusals(client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch) -> None:
    assert (await client.get("/v1/tools")).status_code == 401
    bad = await client.post("/v1/tools/read_url", headers=_auth("nope"), json={})
    assert bad.status_code == 401
    assert "令牌" in bad.json()["error"]

    token = await _token(tools=("read_url",))
    listed = (await client.get("/v1/tools", headers=_auth(token))).json()["tools"]
    assert [t["name"] for t in listed] == ["read_url"]
    assert listed[0]["parameters"]["required"] == ["url_or_handle"]
    assert listed[0]["description"].startswith("读取网页正文")
    unknown = await client.post("/v1/tools/send_message", headers=_auth(token), json={})
    assert unknown.status_code == 404
    assert unknown.json()["error"].endswith("代码里能调用的工具：read_url")
    assert (
        await client.post("/v1/tools/view_image", headers=_auth(token), json={"handle": "img#1"})
    ).status_code == 403
    invalid = await client.post("/v1/tools/read_url", headers=_auth(token), json={"url": PICTURE})
    assert invalid.status_code == 422
    assert "url_or_handle" in invalid.json()["error"]
    not_json = await client.post("/v1/tools/read_url", headers=_auth(token), content=b"{oops")
    assert not_json.status_code == 422

    monkeypatch.setattr(bridge_http, "MAX_BODY_BYTES", 256)
    big = await client.post("/v1/tools/read_url", headers=_auth(token), json={"url_or_handle": "x" * 300})
    assert big.status_code == 413


async def test_tool_calls_and_media_fetches_share_the_limit(client: httpx.AsyncClient) -> None:
    token = await _token(limit=2)
    ok = await client.post("/v1/tools/read_url", headers=_auth(token), json={"url_or_handle": PICTURE})
    assert ok.status_code == 200
    assert "img#1" in ok.json()["text"]
    missing = await client.post("/v1/media", headers=_auth(token), json={"ref": "img#9"})
    assert missing.status_code == 404
    assert "img#9" in missing.json()["error"]
    over = await client.post("/v1/tools/read_url", headers=_auth(token), json={"url_or_handle": PICTURE})
    assert over.status_code == 429
    assert "2 次" in over.json()["error"]


class _Backend:
    """A workspace whose ``ygg sh run`` executes a script that calls the bridge with the step's bridge.json."""

    ygg = SandboxdWorkspace.ygg

    def __init__(self, client: httpx.AsyncClient, call: tuple[str, dict[str, Any]] | None = None) -> None:
        self.client = client
        self.call = call or ("read_url", {"url_or_handle": PICTURE})
        self.files: dict[str, bytes] = {}
        self.answers: list[httpx.Response] = []

    async def admit(self, timeout: float | None) -> tuple[float | None, str | None]:  # noqa: ASYNC109
        return timeout, None

    def take_notice(self) -> str | None:
        return None

    async def write_bytes(self, path: str, data: bytes) -> None:
        self.files[path] = data

    async def exec(self, argv: list[str], **_: Any) -> ExecResult:
        cfg = json.loads(self.files[f"{argv[3]}/bridge.json"])
        assert cfg["url"] == URL
        name, args = self.call
        self.answers.append(await self.client.post(f"/v1/tools/{name}", headers=_auth(cfg["token"]), json=args))
        result = {"exit": 0, "timed_out": False, "duration": 0.3, "output": "done\n", "truncated": False}
        return ExecResult(0, (json.dumps(result) + "\n").encode(), b"")


async def test_a_live_runs_call_lands_in_the_run_and_ends_with_it(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(grants, "bridge_url", lambda: URL)
    backend = _Backend(client)
    ctx = run_ctx(
        group_id=GROUP,
        sandbox=SimpleNamespace(backend=backend),
        tool_call_id="call-sh",
        invocation_id="inv-9",
    )
    started = time.time()
    text = str(await sh(ctx, "python3 fetch.py"))
    [answer] = backend.answers
    assert answer.status_code == 200
    assert "img#1" in answer.json()["text"]
    # The handle the code's call registered is the run's.
    h = ctx.deps.handles.get("img#1")
    assert h is not None
    assert h.data["url"] == PICTURE
    assert text.startswith("[退出码 0")
    assert "（代码里调用了 read_url×1，共 " in text.splitlines()[-1]
    assert ctx.deps.spend.calls["ygg:read_url"] == 1
    assert ctx.deps.spend.calls["read_url"] == 0
    # The transcript keeps the call in full under the sh call that made it.
    recorder = TranscriptRecorder(tools={"call-sh": ToolRecord("sh", started, time.time(), result=text)})
    [entry] = [e for e in entries(recorder, ctx.deps.notes) if e.call_id == "call-sh"]
    assert entry.bridge is not None
    [call] = entry.bridge
    assert (call.name, call.args, call.outcome) == ("read_url", {"url_or_handle": PICTURE}, "ok")
    assert "img#1" in (call.parts[0].text or "")  # pyright: ignore[reportAttributeAccessIssue]

    await bridge.close_run(ctx.deps)
    token = json.loads(next(v for k, v in backend.files.items() if k.endswith("/bridge.json")))["token"]
    after = await client.post("/v1/tools/read_url", headers=_auth(token), json={"url_or_handle": PICTURE})
    assert after.status_code == 401


async def test_code_of_a_live_run_renders_a_picture_the_reply_can_embed(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(grants, "bridge_url", lambda: URL)
    monkeypatch.setattr(APP_CONFIG, "render_url", "http://render.example.com/")
    rendered: list[str] = []

    async def render(_kind: str, source: str, **_: Any) -> tuple[list[bytes], list[str]]:
        rendered.append(source)
        return [png("red")], []

    monkeypatch.setattr(images.renderer, "render", render)
    backend = _Backend(client, ("render_markdown", {"markdown": "```python\nx = 1\n```", "caption": "peano.py"}))
    ctx = run_ctx(group_id=GROUP, sandbox=SimpleNamespace(backend=backend), tool_call_id="call-sh")

    text = str(await sh(ctx, "python3 render.py"))  # the script doesn't print what the call returned

    assert backend.answers[0].status_code == 200
    assert rendered == ["```python\nx = 1\n```"]
    assert text.splitlines()[-1].startswith("render_markdown：已生成 img#1（peano.py）")
    reply = BotReply(mode="forward", sections=[Section(content="如图", images=["img#1"])])
    assert colors(await images.reply_images(ctx.deps, reply)) == {"img#1": ("red", "peano.py")}

    # Not for the jobs a run starts: they have no reply to embed the picture in.
    assert "render_markdown" in bridge.allowed_tools(Settings(), GROUP, live=True)
    assert "render_markdown" not in bridge.allowed_tools(Settings(), GROUP)
    await bridge.close_run(ctx.deps)
    detached = await _token(job_id="job-x", tools=("render_markdown",))
    refused = await client.post("/v1/tools/render_markdown", headers=_auth(detached), json={"markdown": "x"})
    assert refused.status_code == 409
    assert len(rendered) == 1


async def test_code_of_a_live_run_draws_a_picture_that_counts_as_the_runs(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(grants, "bridge_url", lambda: URL)
    asked: list[str] = []

    async def draw(prompt: str, **_: Any) -> GeneratedImages:
        asked.append(prompt)
        return GeneratedImages([(png("blue"), "image/png")], "or/image-model", 12, 4000, 0.04)

    monkeypatch.setattr(images, "generate_images", draw)
    tools = {"enabled": [*Settings().tools.enabled, "generate_image"]}
    settings = Settings.model_validate({"tools": tools, "moderation": {"enabled": False}})
    backend = _Backend(client, ("generate_image", {"prompt": "一只蓝色的猫"}))
    ctx = run_ctx(group_id=GROUP, settings=settings, sandbox=SimpleNamespace(backend=backend), tool_call_id="call-sh")

    text = str(await sh(ctx, "python3 draw.py"))

    assert backend.answers[0].status_code == 200
    assert asked == ["一只蓝色的猫"]
    assert "generate_image：已生成 img#1" in text
    reply = BotReply(mode="plain", sections=[Section(content="", images=["img#1"])])
    assert colors(await images.reply_images(ctx.deps, reply)) == {"img#1": ("blue", "")}
    assert len(ctx.deps.drawn) == 1  # toward the run's cap, like a call of the model's own
    assert "generate_image" not in bridge.allowed_tools(settings, GROUP)  # not for the jobs a run starts
    await bridge.close_run(ctx.deps)


async def test_a_job_grant_resolves_the_requesting_runs_handles_as_text_and_bytes(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, fake_redis: fakeredis.FakeAsyncRedis
) -> None:
    handles = Handles()
    for i in range(3):
        handles.add("image", {"url": f"https://img.example.com/{i}.png"})
    asked_for = job(GROUP, id="job7", handles=handles.dump())
    await fake_redis.hset(job_key(asked_for.id), mapping=asked_for.to_hash())  # pyright: ignore[reportArgumentType, reportGeneralTypeIssues]
    downloads: list[str] = []

    async def download(url: str, max_bytes: int, *, guarded: bool = False) -> bytes:
        downloads.append(url)
        return png("red")

    monkeypatch.setattr(media_mod, "download", download)
    recorded: list[tuple[str, list[Entry]]] = []

    async def append(job_id: str, items: list[Entry], blobs: Any, *, full: bool) -> None:
        recorded.append((job_id, items))

    monkeypatch.setattr(bridge, "append_job", append)
    token = await _token(job_id=asked_for.id)

    got = await client.post("/v1/media", headers=_auth(token), json={"ref": "img#3"})
    assert got.status_code == 200
    assert got.content == png("red")
    assert got.headers["content-type"] == "image/png"
    assert got.headers["x-ygg-file-name"] == "img-3.png"
    assert downloads == ["https://img.example.com/2.png"]
    [(job_id, [entry])] = recorded
    assert job_id == "job7"
    assert entry.bridge is not None
    assert (entry.bridge[0].name, entry.bridge[0].args) == ("media", {"ref": "img#3"})

    # view_image describes the picture even for a route that sees images: bridge results are text.
    monkeypatch.setattr(attachments, "sees_images", lambda _task: True)

    async def vision(_ctx: Any, images: list[Any], question: str) -> str:
        return f"{question}：一个红色方块"

    monkeypatch.setattr(attachments, "vision", vision)
    seen = await client.post(
        "/v1/tools/view_image", headers=_auth(token), json={"handle": "img#3", "question": "是什么"}
    )
    assert seen.status_code == 200
    assert seen.json()["text"] == "（以下是另一个模型写的图片描述）\n是什么：一个红色方块"


async def test_parallel_calls_outside_a_live_run_share_their_handles(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Runner:
        async def get(self, _job_id: str) -> None:
            await asyncio.sleep(0.05)  # the second call arrives while the first still looks its job up

    monkeypatch.setattr(bridge, "runner", Runner)
    token = await _token(job_id="job-parallel")
    urls = [PICTURE, "https://img.example.com/dog.png"]
    calls = [client.post("/v1/tools/read_url", headers=_auth(token), json={"url_or_handle": url}) for url in urls]
    texts = "\n".join([answer.json()["text"] for answer in await asyncio.gather(*calls)])
    assert "img#1" in texts
    assert "img#2" in texts
