"""Transcripts of real agent runs: what the console shows for tool images, retries, failures, cancellations, runs
still going, and with content capture off."""

import asyncio
import io
import json
from typing import Any

import httpx
import pytest
from PIL import Image
from pydantic_ai import Agent, BinaryContent, ModelRetry, RunContext, Tool, ToolReturn
from pydantic_ai.capabilities import AbstractCapability, Capability
from pydantic_ai.exceptions import ModelAPIError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.tools import ToolDefinition

from tests.support.agent import run_ctx
from tests.support.files import png
from tests.support.models import streaming_model
from tests.support.qq import FakeQQ
from tests.support.routes import Routes
from tests.support.run import Script
from yggdrasil.core.settings import Settings
from yggdrasil.domain.media import keep_context_images, model_image
from yggdrasil.domain.moderation import image as image_moderation
from yggdrasil.domain.transcript import store
from yggdrasil.domain.transcript.capture import TranscriptRecorder, entries, take_side_calls
from yggdrasil.domain.transcript.notes import Blob, TraceNotes, blob_id
from yggdrasil.domain.transcript.schema import Entry, ImagePart, QQContextDisplay, QQMessage
from yggdrasil.domain.transcript.schema import ToolCallPart as TcPart
from yggdrasil.llm.errors import note_fallback
from yggdrasil.llm.registry import ResolvedModel
from yggdrasil.llm.streaming import drain_events
from yggdrasil.qq.model import QQError
from yggdrasil.runs.agent.tools import base as tool_base
from yggdrasil.runs.agent.tools import images as image_tools

PNG = b"\x89PNG\r\n\x1a\n-fake-image"


def _agent(
    respond: Any, recorder: TranscriptRecorder, slow_started: asyncio.Event | None = None
) -> Agent[TraceNotes, str]:
    agent: Agent[TraceNotes, str] = Agent(
        FunctionModel(respond), deps_type=TraceNotes, instructions="你是群聊助手。", capabilities=[recorder]
    )

    @agent.tool
    async def view_image(ctx: RunContext[TraceNotes], id: int) -> ToolReturn:
        ctx.deps.image(PNG, "image/png", segment={"ref": "abc.png", "url": "https://example.com/abc.png", "sha1": ""})
        return ToolReturn(return_value=f"图片 #{id}", content=[BinaryContent(PNG, media_type="image/png")])

    @agent.tool
    async def lookup(ctx: RunContext[TraceNotes], q: str) -> str:
        """查一个词条。"""
        if q == "bad":
            raise ModelRetry("q 不能是 bad")
        return f"结果：{q}"

    @agent.tool
    async def slow(ctx: RunContext[TraceNotes]) -> str:
        if slow_started is not None:
            slow_started.set()
        await asyncio.sleep(30)
        return "never"

    return agent


def _kinds(items: list[Entry]) -> list[str]:
    return [e.kind if e.kind != "tool" else f"tool:{e.name}:{e.outcome}" for e in items]


async def test_a_run_reads_as_a_conversation() -> None:
    script = Script(
        ToolCallPart("view_image", {"id": 7}, tool_call_id="c1"),
        ToolCallPart("lookup", {"q": "bad"}),
        ToolCallPart("lookup", {"q": "鹈鹕"}),
        TextPart("鹈鹕是一种鸟。"),
    )

    recorder = TranscriptRecorder()
    notes = TraceNotes()
    trigger = QQMessage(user_id=10001, segments=[{"type": "text", "data": {"text": "这是什么"}}])
    notes.context = QQContextDisplay(trigger=trigger)
    result = await _agent(script, recorder).run("看看 #7 是什么", deps=notes)
    assert result.output == "鹈鹕是一种鸟。"

    items = entries(recorder, notes)
    assert _kinds(items) == [
        "system",
        "user",
        "request",  # what the first request carried; the later ones carried the same, so they add none
        "assistant",
        "tool:view_image:ok",
        "assistant",
        "tool:lookup:retry",
        "assistant",
        "tool:lookup:ok",
        "assistant",
    ]
    assert items[0].parts[0].text == "你是群聊助手。"  # pyright: ignore[reportAttributeAccessIssue]
    # The trigger's QQ context sits on the first user turn only.
    assert items[1].display == notes.context
    call = items[3].parts[0]
    assert isinstance(call, TcPart)
    assert (call.id, call.args) == ("c1", {"id": 7})
    # The image view_image handed the model shows on its tool entry (not as a separate user turn), kept as a blob
    # that also stands in for the QQ image segment it came from.
    image = items[4].parts[1]
    assert isinstance(image, ImagePart)
    assert image.blob == blob_id(PNG)
    assert notes.blobs[blob_id(PNG)].data == PNG
    assert notes.image_keys == {"abc.png": blob_id(PNG)}
    assert "q 不能是 bad" in (items[6].parts[0].text or "")  # pyright: ignore[reportAttributeAccessIssue]
    assert items[-1].model == "function:Script:"  # the name the model reported
    assert all(e.duration_ms is not None for e in items if e.kind == "assistant")


async def test_a_failed_run_keeps_what_happened_before_the_failure() -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart("lookup", {"q": "鹈鹕"}, tool_call_id="c1")])
        raise RuntimeError("provider exploded")

    recorder = TranscriptRecorder()
    notes = TraceNotes()
    with pytest.raises(RuntimeError):
        await _agent(respond, recorder).run("问个问题", deps=notes)

    items = entries(recorder, notes)
    assert _kinds(items) == ["system", "user", "request", "assistant", "tool:lookup:ok", "event"]
    assert items[4].parts[0].text == "结果：鹈鹕"  # pyright: ignore[reportAttributeAccessIssue]
    assert items[-1].level == "error"
    assert "provider exploded" in (items[-1].text or "")


async def test_a_running_tool_has_no_result_until_the_run_is_cancelled() -> None:
    steps: list[int] = []
    recorder = TranscriptRecorder(on_change=lambda: steps.append(len(recorder.history)))
    notes = TraceNotes()
    started = asyncio.Event()
    agent = _agent(Script(ToolCallPart("slow", {})), recorder, started)
    task = asyncio.create_task(agent.run("跑个慢的", deps=notes))
    await started.wait()
    # While the run goes: the call is there without a result (the console shows it as running).
    assert _kinds(entries(recorder, notes, live=True)) == ["system", "user", "request", "assistant"]
    assert steps == [1, 2, 2]  # the request sent, its answer, the tool started
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    items = entries(recorder, notes)
    assert _kinds(items) == ["system", "user", "request", "assistant", "tool:slow:cancelled"]
    assert items[-1].parts == []


async def test_request_pictures_the_run_never_loaded_are_kept_for_the_console(monkeypatch: pytest.MonkeyPatch) -> None:
    def image(name: str) -> dict[str, Any]:
        data = {"ref": name, "url": f"https://qq.example.com/{name}", "sha1": "", "sticker": False}
        return {"type": "image", "data": data}

    Routes({"https://qq.example.com/quoted.png": httpx.Response(200, content=png("orange"))}).install(monkeypatch)
    qq = FakeQQ({"media_url": QQError("expired")})
    notes = TraceNotes()
    notes.context = QQContextDisplay(
        trigger=QQMessage(user_id=2, segments=[image("seen.png"), {"type": "text", "data": {"text": "这是啥"}}]),
        quoted=QQMessage(user_id=3, segments=[image("quoted.png"), image("gone.png")]),
    )
    seen = notes.image(png("red"), "image/png", segment=image("seen.png")["data"])  # the run showed it to the model

    await keep_context_images(qq, 990001, 2, notes)

    assert set(notes.image_keys) == {"seen.png", "quoted.png"}  # the one QQ no longer serves is left as a link
    assert notes.image_keys["seen.png"] == seen
    kept = Image.open(io.BytesIO(notes.blobs[notes.image_keys["quoted.png"]].data)).convert("RGB")
    assert kept.getpixel((0, 0)) == (255, 165, 0)


async def test_metadata_mode_keeps_shapes_without_content() -> None:
    script = Script(ToolCallPart("view_image", {"id": 7}), TextPart("一只鸟"))
    recorder = TranscriptRecorder()
    notes = TraceNotes(full=False)
    # The pipeline sets the prompt's QQ context whatever the mode; none of it may be kept.
    notes.context = QQContextDisplay(
        trigger=QQMessage(user_id=10001, segments=[{"type": "text", "data": {"text": "群聊原文"}}])
    )
    await _agent(script, recorder).run("看看 #7", deps=notes)

    items = entries(recorder, notes)
    assert _kinds(items) == ["system", "user", "request", "assistant", "tool:view_image:ok", "assistant"]
    dumped = json.dumps([e.model_dump(mode="json") for e in items], ensure_ascii=False)
    for secret in ("你是群聊助手", "看看 #7", "图片 #7", "一只鸟", '"id": 7', "群聊原文"):
        assert secret not in dumped
    # Sizes, roles and tool names survive; no image bytes are kept.
    assert items[1].parts[0].chars == len("看看 #7")  # pyright: ignore[reportAttributeAccessIssue]
    call = items[3].parts[0]
    assert isinstance(call, TcPart)
    assert (call.name, call.args) == ("view_image", None)
    assert call.chars > 0
    assert notes.blobs == {}
    assert notes.image_keys == {}


async def test_the_record_holds_what_each_request_offered_the_model() -> None:
    """Whether the model had a tool, and what it was told about it, is read from the record: with content capture
    off too, since definitions and settings are code and configuration."""
    script = Script(ToolCallPart("lookup", {"q": "鹈鹕"}), TextPart("一只鸟"))
    recorder = TranscriptRecorder()
    notes = TraceNotes(full=False)
    await _agent(script, recorder).run("这是什么", deps=notes, model_settings={"temperature": 0.2})

    items = entries(recorder, notes)
    # One before the first answer; the second request carried the same, so it adds none.
    assert _kinds(items) == ["system", "user", "request", "assistant", "tool:lookup:ok", "assistant"]
    request = items[2]
    assert request.settings == {"temperature": 0.2}
    assert request.tool_count == 3
    offered = {tool.name: tool for tool in request.tools or []}
    assert set(offered) == {"view_image", "lookup", "slow"}
    assert offered["lookup"].description == "查一个词条。"
    assert offered["lookup"].parameters["properties"] == {"q": {"type": "string"}}


async def test_a_later_request_shows_only_what_changed() -> None:
    script = Script(ToolCallPart("first", {}), TextPart("好"))

    class OnceOnly(AbstractCapability[Any]):
        async def prepare_tools(self, ctx: RunContext[Any], tool_defs: list[ToolDefinition]) -> list[ToolDefinition]:
            return tool_defs if ctx.usage.requests == 0 else [tool for tool in tool_defs if tool.name != "first"]

    recorder = TranscriptRecorder()
    agent = Agent(FunctionModel(script), capabilities=[recorder, OnceOnly()])

    @agent.tool_plain
    async def first() -> str:
        return "一"

    @agent.tool_plain
    async def second() -> str:
        return "二"

    await agent.run("开始")

    requests = [e for e in entries(recorder, TraceNotes()) if e.kind == "request"]
    assert [(e.tool_count, [t.name for t in e.tools or []], e.dropped) for e in requests] == [
        (2, ["first", "second"], []),
        (1, [], ["first"]),
    ]
    assert requests[1].settings is None  # as before


async def test_a_skills_tools_show_once_the_model_has_loaded_it() -> None:
    """The record holds what the model saw: a tool of a skill not loaded yet goes out with the request but hidden,
    so it is no part of it."""
    script = Script(ToolCallPart("load_capability", {"id": "birds"}), TextPart("好"))

    async def pelican() -> str:
        """鹈鹕的资料。"""
        return "一种鸟"

    async def plain() -> str:
        return "常驻"

    skill = Capability[Any](
        id="birds", description="鸟类资料", instructions="查鸟用 pelican。", tools=[Tool(pelican)], defer_loading=True
    )
    recorder = TranscriptRecorder()
    await Agent(FunctionModel(script), tools=[Tool(plain)], capabilities=[recorder, skill]).run("查鸟")

    requests = [e for e in entries(recorder, TraceNotes()) if e.kind == "request"]
    assert [(e.tool_count, sorted(t.name for t in e.tools or [])) for e in requests] == [
        (2, ["load_capability", "plain"]),
        (3, ["pelican"]),
    ]


async def test_an_answer_from_the_fallback_model_says_what_the_first_choice_failed_with() -> None:
    # Agents stream every request, and a streamed request is opened by the task that reads the stream, not the one
    # the recorder wraps it in: the note was lost there.
    def down(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise ModelAPIError("primary", "upstream overloaded")

    def up(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart("备用模型答的")])

    recorder = TranscriptRecorder()
    model = FallbackModel(streaming_model(down), streaming_model(up), fallback_on=note_fallback)
    await Agent(model, capabilities=[recorder]).run("在吗", event_stream_handler=drain_events)

    items = entries(recorder, TraceNotes())
    assert _kinds(items) == ["user", "request", "event", "assistant"]
    assert items[2].level == "warn"
    assert "upstream overloaded" in (items[2].text or "")


def _vision_route(monkeypatch: pytest.MonkeyPatch, answer: str) -> None:
    """The vision route answers every call with ``answer``."""

    def respond(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(answer)])

    def route(task: str, **_: Any) -> ResolvedModel:
        return ResolvedModel(task, streaming_model(respond), {"temperature": 0.0}, {}, "test/eyes")

    monkeypatch.setattr(tool_base, "chat_model", route)
    monkeypatch.setattr(image_moderation, "chat_model", route)


async def test_a_picture_described_for_a_tool_is_kept_with_the_call_that_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    """The vision route's own request and answer were nowhere: only the text the tool passed on."""
    _vision_route(monkeypatch, "一只橙色的猫")
    ctx = run_ctx(tool_call_id="c1")

    assert await tool_base.vision(ctx, [model_image(png("orange"))], "这是什么") == "一只橙色的猫"

    [call] = take_side_calls(ctx.deps.notes, "c1") or []
    assert call.name == "vision"
    assert _kinds(call.entries) == ["system", "user", "request", "assistant"]
    asked = call.entries[1]
    assert asked.display is None  # the run's QQ context belongs to the run's own first turn
    assert asked.parts[0].text == "这是什么"  # pyright: ignore[reportAttributeAccessIssue]
    assert any(isinstance(part, ImagePart) and part.blob in ctx.deps.notes.blobs for part in asked.parts)
    assert call.entries[2].settings == {"temperature": 0.0}
    assert call.entries[3].parts[0].text == "一只橙色的猫"  # pyright: ignore[reportAttributeAccessIssue]
    assert take_side_calls(ctx.deps.notes, "c1") is None  # taken, not kept twice


async def test_a_picture_moderated_outside_any_tool_shows_after_the_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _vision_route(monkeypatch, "UNSAFE: gore")
    moderated = Settings.model_validate({"moderation": {"enabled": True, "check_output": True}})
    ctx = run_ctx(settings=moderated)

    with pytest.raises(Exception, match="审核没通过"):
        await image_tools.screen_image(ctx.deps, png())

    [event] = entries(TranscriptRecorder(), ctx.deps.notes)
    assert (event.kind, event.text) == ("event", "另外调用了模型：image_moderation")
    [call] = event.calls or []
    assert _kinds(call.entries) == ["system", "user", "request", "assistant"]
    assert call.entries[3].parts[0].text == "UNSAFE: gore"  # pyright: ignore[reportAttributeAccessIssue]


def _png(*frames: Image.Image) -> bytes:
    out = io.BytesIO()
    frames[0].save(out, "PNG", save_all=len(frames) > 1, append_images=frames[1:])
    return out.getvalue()


def test_a_kept_png_becomes_a_webp_unless_that_would_lose_something() -> None:
    photo = Image.effect_mandelbrot((400, 300), (-3, -2.5, 2, 2.5), 100).convert("RGB")
    kept = store.smaller(Blob(_png(photo), "image/png"))
    with Image.open(io.BytesIO(kept.data)) as img:
        assert (kept.mime, img.format, img.size) == ("image/webp", "WEBP", (400, 300))

    glass = photo.convert("RGBA")
    glass.putalpha(Image.linear_gradient("L").resize(photo.size))
    with Image.open(io.BytesIO(store.smaller(Blob(_png(glass), "image/png")).data)) as img:
        assert img.format == "WEBP"
        assert img.convert("RGBA").getchannel("A").getextrema() == glass.getchannel("A").getextrema()

    for as_it_is in (
        Blob(_png(photo, photo.rotate(90)), "image/png"),  # an animation
        Blob(_png(Image.new("RGB", (20, 16384))), "image/png"),  # longer than a WebP can be
        Blob(PNG, "image/png"),  # broken
        Blob(b"GIF89a", "image/gif"),
    ):
        assert store.smaller(as_it_is) is as_it_is
