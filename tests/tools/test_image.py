"""generate_image: OpenAI/OpenRouter image generation, model tiers, and the picture becoming an ``img#N`` handle the
reply sends (moderated when it is made). Then ``send_image``, the message a picture goes out in."""

import base64
import io
import json
import os
from collections.abc import Callable
from typing import Any

import httpx
import nonebot
import pytest
from PIL import Image
from pydantic_ai import RunContext

from tests.support.agent import run_ctx
from tests.support.files import color_of, colors, png
from tests.support.qq import FakeQQ
from tests.support.routes import Routes
from yggdrasil import runtime
from yggdrasil.agent import media
from yggdrasil.agent.deps import Deps, Handle
from yggdrasil.agent.schema import BotReply, Section
from yggdrasil.agent.tools import images
from yggdrasil.delivery import send
from yggdrasil.ingest.writer import IncomingMessage
from yggdrasil.llm import registry
from yggdrasil.moderation.image import ImageVerdict
from yggdrasil.qq.model import Message, QQError, Sender, Unconfirmed
from yggdrasil.settings import Settings

pytestmark = pytest.mark.usefixtures("kept_pictures")

GROUP, TRIGGER, SENT = 10001, 555, 77
MODEL = "openai/gpt-image-test"
IMAGES = "https://openrouter.example.com/api/v1/images"


def _ok(picture: bytes, cost: float = 0.04) -> httpx.Response:
    item = {"b64_json": base64.b64encode(picture).decode(), "media_type": "image/png"}
    return httpx.Response(
        200, json={"data": [item], "usage": {"prompt_tokens": 12, "completion_tokens": 4175, "cost": cost}}
    )


@pytest.fixture
def upstream(monkeypatch: pytest.MonkeyPatch, snapshot: Callable[..., runtime.Snapshot]) -> Routes:
    """The image route's provider; ``answers[IMAGES]`` is what it draws."""
    provider = runtime.ProviderInfo(1, "or", "https://openrouter.example.com/api/v1", "sk-test", {}, True, ())
    snapshot(
        providers={1: provider}, routes={"image": runtime.Route("image", 1, MODEL, {"quality": "high"}, None, None, {})}
    )
    routes = Routes({IMAGES: _ok(png())})
    routes.install(monkeypatch)
    return routes


def _body(upstream: Routes) -> dict[str, Any]:
    return json.loads(upstream.seen[-1].content)


def _qq(*, timeout: bool = False, fetched: bool = True) -> FakeQQ:
    """QQ confirms the picture as message ``SENT`` (or never does) and, unless ``fetched`` is off, hands it back as
    it may hand our own pictures back: with a ref but an empty url."""
    stored = {"type": "image", "data": {"ref": "res-abc", "url": "", "summary": "[图片]", "sticker": False, "sha1": ""}}
    return FakeQQ(
        {
            "send": Unconfirmed("no answer within 120s") if timeout else SENT,
            "message": (
                (lambda message_id, **_: Message(message_id, GROUP, Sender(10000, ""), 0, [stored]))
                if fetched
                else QQError("message not found")
            ),
        }
    )


def _sent(qq: FakeQQ) -> list[list[dict[str, Any]]]:
    return [call["segments"] for call in qq.called("send")]


def _ctx(qq: FakeQQ | None = None, *, moderated: bool = False) -> RunContext[Deps]:
    settings = Settings.model_validate({"moderation": {"enabled": moderated, "check_output": moderated}})
    return run_ctx(
        qq=qq,
        group_id=GROUP,
        user_id=20001,
        settings=settings,
        tool_call_id="call_1",
        trigger_message_id=TRIGGER,
        self_id=10000,
    )


def _naming(*keys: str) -> BotReply:
    return BotReply(mode="plain", sections=[Section(content="", images=list(keys))])


async def test_a_drawn_picture_is_a_handle_the_reply_sends(upstream: Routes):
    qq = _qq()
    ctx = _ctx(qq)
    result = await images.generate_image(ctx, "一只戴墨镜的猫", aspect_ratio="16:9", caption="墨镜猫")

    assert upstream.seen[0].url.path == "/api/v1/images"
    assert upstream.seen[0].headers["authorization"] == "Bearer sk-test"
    # The route's params go along; "auto" would leave aspect_ratio out.
    assert _body(upstream) == {
        "quality": "high",
        "model": MODEL,
        "prompt": "一只戴墨镜的猫",
        "n": 1,
        "aspect_ratio": "16:9",
    }
    assert "img#1" in str(result)
    assert "$0.040" in str(result)
    # Drawing sends nothing and is no action a run could end on with mode=done: the reply has to name the picture.
    assert _sent(qq) == []
    assert ctx.deps.actions == []
    assert colors(await images.reply_images(ctx.deps, _naming("img#1"))) == {"img#1": ("red", "墨镜猫")}


async def test_a_drawn_picture_can_be_drawn_over(upstream: Routes):
    ctx = _ctx()
    await images.generate_image(ctx, "一只猫")
    upstream.answers[IMAGES] = _ok(png("blue"))
    result = await images.generate_image(ctx, "改成蓝色", references=["img#1"])
    assert "img#2" in str(result)
    reference = _body(upstream)["input_references"][0]["image_url"]["url"]
    assert color_of(base64.b64decode(reference.split(",", 1)[1])) == "red"
    # Only the one the reply names goes out.
    assert colors(await images.reply_images(ctx.deps, _naming("img#2"))) == {"img#2": ("blue", "")}


async def test_a_large_picture_is_kept_as_a_smaller_webp_of_the_same_size(upstream: Routes):
    noisy = io.BytesIO()
    Image.frombytes("RGB", (512, 512), os.urandom(512 * 512 * 3)).save(noisy, "PNG")  # over the 600 KB send limit
    upstream.answers[IMAGES] = _ok(noisy.getvalue())
    ctx = _ctx()
    await images.generate_image(ctx, "x")
    [(sent, _caption)] = (await images.reply_images(ctx.deps, _naming("img#1"))).values()
    assert media.media_type(sent) == "image/webp"
    assert len(sent) <= 600 * 1024
    assert Image.open(io.BytesIO(sent)).size == (512, 512)


async def test_reference_images_go_as_data_urls(upstream: Routes):
    blue = png("blue")
    async with upstream.client() as client:
        await registry.generate_images("改成蓝色", references=[(blue, "image/png")], client=client)
    url = _body(upstream)["input_references"][0]["image_url"]["url"]
    assert url == "data:image/png;base64," + base64.b64encode(blue).decode()
    assert "aspect_ratio" not in _body(upstream)


async def test_a_refusal_reaches_the_model_and_leaves_no_picture(upstream: Routes):
    upstream.answers[IMAGES] = httpx.Response(400, json={"error": {"message": "Request rejected by the safety system"}})
    ctx = _ctx()
    result = await images.generate_image(ctx, "x")
    assert "画图失败：400 Request rejected by the safety system" in str(result)
    assert ctx.deps.handles.items == {}


async def test_a_run_draws_only_so_many_pictures(upstream: Routes):
    ctx = _ctx()
    upstream.answers[IMAGES] = httpx.Response(400, json={"error": {"message": "busy"}})
    await images.generate_image(ctx, "x")  # nothing drawn: does not count
    for i in range(images.MAX_DRAWN):
        upstream.answers[IMAGES] = _ok(png(size=(8 + i, 8)))
        assert f"img#{i + 1}" in str(await images.generate_image(ctx, "x"))
    asked = len(upstream.seen)
    result = await images.generate_image(ctx, "x")
    assert f"已经画了 {images.MAX_DRAWN} 张" in str(result)
    assert len(upstream.seen) == asked  # refused before anything was paid for


async def test_a_drawn_picture_is_moderated_once_when_it_is_made(upstream: Routes, monkeypatch: pytest.MonkeyPatch):
    checked: list[bytes] = []

    async def safe(blob: bytes) -> ImageVerdict:
        checked.append(blob)
        return ImageVerdict(True, "", "vision-model", 10, 2)

    monkeypatch.setattr(images, "check_image", safe)
    ctx = _ctx(moderated=True)
    await images.generate_image(ctx, "x")
    assert len(await images.reply_images(ctx.deps, _naming("img#1"))) == 1
    assert len(checked) == 1


async def test_an_unsafe_picture_is_no_handle(upstream: Routes, monkeypatch: pytest.MonkeyPatch):
    async def unsafe(_blob: bytes) -> ImageVerdict:
        return ImageVerdict(False, "gore", "vision-model", 10, 2)

    monkeypatch.setattr(images, "check_image", unsafe)
    ctx = _ctx(moderated=True)
    result = await images.generate_image(ctx, "x")
    assert "审核没通过（gore）" in str(result)
    assert ctx.deps.handles.items == {}


async def _send(qq: FakeQQ, picture: bytes, text: str = "") -> int | None:
    return await send.send_image(
        qq, group_id=GROUP, user_id=20001, reply_to=TRIGGER, images=[picture], text=text, self_id=10000, nickname=""
    )


async def test_a_picture_is_sent_replying_to_the_trigger_and_kept(recorded: list[IncomingMessage]):
    qq = _qq()
    assert await _send(qq, png(), "画好了") == SENT

    [message] = _sent(qq)
    assert message[0] == {"type": "reply", "data": {"message_id": TRIGGER}}
    assert message[1] == {"type": "text", "data": {"text": "画好了"}}
    assert message[2]["type"] == "image"
    assert base64.b64decode(message[2]["data"]["uri"].removeprefix("base64://")) == png()
    # Our own record keeps the picture, so a later "改一下这张图" can load it again although QQ gave no url for it.
    [own] = recorded
    assert own.is_self
    assert own.qq_message_id == SENT
    [segment] = own.segments
    assert (segment["type"], segment["data"]["ref"]) == ("image", "res-abc")
    again = await media.media_bytes(qq, GROUP, 20001, Handle("img#1", "image", segment["data"]), 1 << 20)
    assert again == (png(), "file")


async def test_a_picture_qq_wont_hand_back_is_still_kept(recorded: list[IncomingMessage]):
    qq = _qq(fetched=False)
    await _send(qq, png())
    [own] = recorded
    reply, segment = own.segments
    assert reply == {"type": "reply", "data": {"message_id": TRIGGER}}
    assert (segment["type"], segment["data"]["ref"], segment["data"]["url"]) == ("image", "", "")
    again = await media.media_bytes(qq, GROUP, 20001, Handle("img#1", "image", segment["data"]), 1 << 20)
    assert again == (png(), "file")


async def test_an_unconfirmed_picture_is_not_reported_as_failed(recorded: list[IncomingMessage]):
    # QQ can take longer than the call's timeout to confirm a picture it did post (the first prod drawing): the
    # caller learns it most likely went out and must not post it again.
    qq = _qq(timeout=True)
    assert await _send(qq, png()) is None
    [call] = qq.called("send")
    assert call["reply_timeout"] > nonebot.get_driver().config.api_timeout
    assert recorded == []  # no message id to record it under


@pytest.mark.parametrize(
    "model",
    [
        "gpt-image-2",
        "gpt-image-2.5-sunburst",
        "gpt-image-2.5-flare",
        "gpt-image-2.6-sunburst",
        "gpt-image-2.6-flare",
        "gpt-image-2.5-flare-2026-09-08",
        "openai/gpt-image-2.6-flare",
    ],
)
async def test_openai_gpt_image_2_generations_and_edits(
    monkeypatch: pytest.MonkeyPatch, snapshot: Callable[..., runtime.Snapshot], model: str
) -> None:
    base = "https://api.openai.com/v1"
    provider = runtime.ProviderInfo(2, "openai", base, "sk-openai", {"cf-aig-authorization": "Bearer cfut_1"}, True, ())
    snapshot(
        providers={2: provider},
        routes={
            "image": runtime.Route("image", 2, model, {"quality": "medium", "output_format": "webp"}, None, None, {})
        },
    )
    picture = png("green")
    ok = httpx.Response(
        200,
        json={
            "data": [{"b64_json": base64.b64encode(picture).decode()}],
            "usage": {"input_tokens": 25, "output_tokens": 1024},
        },
    )
    routes = Routes({f"{base}/images/generations": ok, f"{base}/images/edits": ok})
    routes.install(monkeypatch)

    # 1) OpenAI uses size, including for the 2.5 and 2.6 families.
    async with routes.client() as client:
        gen = await registry.generate_images("一只小猫", aspect_ratio="16:9", client=client)
    assert routes.seen[-1].url.path == "/v1/images/generations"
    assert routes.seen[-1].headers["authorization"] == "Bearer sk-openai"
    assert routes.seen[-1].headers["cf-aig-authorization"] == "Bearer cfut_1"
    assert json.loads(routes.seen[-1].content) == {
        "quality": "medium",
        "output_format": "webp",
        "model": model,
        "prompt": "一只小猫",
        "n": 1,
        "size": "1536x864",
    }
    assert gen.images == [(picture, "image/webp")]
    assert (gen.input_tokens, gen.output_tokens, gen.cost) == (25, 1024, None)

    # 2) Editing with references hits /images/edits as multipart/form-data
    ref_a, ref_b = png("red"), png("blue")
    async with routes.client() as client:
        await registry.generate_images(
            "合并两张图", references=[(ref_a, "image/png"), (ref_b, "image/png")], aspect_ratio="9:16", client=client
        )
    edit_req = routes.seen[-1]
    assert edit_req.url.path == "/v1/images/edits"
    assert "multipart/form-data" in edit_req.headers["content-type"]
    assert b'name="image[]"' in edit_req.content
    assert model.encode() in edit_req.content
    assert b'name="size"\r\n\r\n864x1536' in edit_req.content
    assert b'name="aspect_ratio"' not in edit_req.content
    assert ref_a in edit_req.content
    assert ref_b in edit_req.content


async def test_openai_legacy_gpt_image_1_maps_aspect_ratio_to_size_and_explicit_api_override(
    monkeypatch: pytest.MonkeyPatch, snapshot: Callable[..., runtime.Snapshot]
) -> None:
    base = "https://gateway.example.com/v1"
    provider = runtime.ProviderInfo(3, "relay", base, "sk-relay", {}, True, ())
    snapshot(
        providers={3: provider},
        routes={"image": runtime.Route("image", 3, "gpt-image-1", {"api": "openai"}, None, None, {})},
    )
    routes = Routes({f"{base}/images/generations": _ok(png())})
    routes.install(monkeypatch)
    async with routes.client() as client:
        await registry.generate_images("风景", aspect_ratio="16:9", client=client)
    body = json.loads(routes.seen[-1].content)
    assert "api" not in body
    assert "aspect_ratio" not in body
    assert body["size"] == "1536x1024"

    # Explicit api="openrouter" works even when base_url does not contain "openrouter"
    snapshot(
        providers={3: provider},
        routes={"image": runtime.Route("image", 3, "openai/gpt-image-2", {"api": "openrouter"}, None, None, {})},
    )
    routes.answers[f"{base}/images"] = _ok(png())
    async with routes.client() as client:
        await registry.generate_images("风景", aspect_ratio="16:9", client=client)
    assert routes.seen[-1].url.path == "/v1/images"
    body = json.loads(routes.seen[-1].content)
    assert "api" not in body
    assert body["aspect_ratio"] == "16:9"


@pytest.mark.parametrize("size", [None, "1024x1536"])
async def test_image_26_size_override_and_native_parameters(snapshot, size):
    base = "https://gateway.example/v1/"
    params = {"api": "openai", "quality": "max", "complexity": "high", "background": "transparent"}
    if size:
        params["size"] = size
    provider = runtime.ProviderInfo(1, "gateway", base, None, {}, True, ())
    snapshot(
        providers={1: provider},
        routes={"image": runtime.Route("image", 1, "gpt-image-2.6-sunburst", params, None, None, {})},
    )
    picture = png()
    upstream = Routes(
        {
            base + "images/generations": httpx.Response(
                200, json={"output_format": "webp", "data": [{"b64_json": base64.b64encode(picture).decode()}]}
            )
        }
    )
    async with upstream.client() as client:
        result = await registry.generate_images("test", aspect_ratio="16:9", client=client)
    body = json.loads(upstream.seen[0].content)
    assert body["size"] == (size or "1536x864")
    assert body["quality"] == "max"
    assert body["complexity"] == "high"
    assert body["background"] == "transparent"
    assert "api" not in body
    assert "aspect_ratio" not in body
    assert result.images[0][1] == "image/webp"
    assert "aspect_ratio" not in params


def _animation() -> bytes:
    # Exceeds the still-image side limit: the old delivery pipeline flattened this to PNG.
    frames = [Image.new("RGB", (1600, 8), color) for color in ("red", "blue")]
    out = io.BytesIO()
    frames[0].save(out, "GIF", save_all=True, append_images=frames[1:], duration=[120, 240], loop=2)
    return out.getvalue()


@pytest.mark.parametrize("generation", ["2.5", "2.6"])
@pytest.mark.parametrize(("variant", "family"), [("fast", "flare"), ("precise", "sunburst")])
async def test_both_image_tiers_send_animation_intact(snapshot, monkeypatch, generation, variant, family):
    base = "https://gateway.example/v1"
    provider = runtime.ProviderInfo(1, "gateway", base, "sk-test", {}, True, ())
    snapshot(
        providers={1: provider},
        routes={
            "image": runtime.Route("image", 1, f"gpt-image-{generation}-flare", {}, None, None, {}),
            "image_precise": runtime.Route("image_precise", 1, f"gpt-image-{generation}-sunburst", {}, None, None, {}),
        },
    )
    animation = _animation()
    upstream = Routes(
        {
            base + "/images/generations": httpx.Response(
                200, json={"output_format": "gif", "data": [{"b64_json": base64.b64encode(animation).decode()}]}
            )
        }
    )
    upstream.install(monkeypatch)
    checked = []

    async def safe(blob):
        checked.append(blob)
        return ImageVerdict(True)

    monkeypatch.setattr(images, "check_image", safe)
    ctx = _ctx(_qq(), moderated=True)
    result = await images.generate_image(
        ctx,
        "循环眨眼",
        variant=variant,
        output_format="gif",
        frame_count=2,
        frame_duration_ms=120,
        aspect_ratio="16:9",
    )
    body = json.loads(upstream.seen[0].content)
    assert body["model"] == f"gpt-image-{generation}-{family}"
    assert body["output_format"] == "gif"
    assert body["frame_count"] == 2
    assert body["frame_duration_ms"] == 120
    assert body["size"] == "768x432"
    assert checked == [animation]
    assert "img#1" in str(result)
    [(sent_bytes, _caption)] = (await images.reply_images(ctx.deps, _naming("img#1"))).values()
    assert sent_bytes == animation
    with Image.open(io.BytesIO(sent_bytes)) as sent:
        assert getattr(sent, "n_frames", 1) == 2
        assert sent.info["loop"] == 2
        assert sent.info["duration"] == 120
        sent.seek(1)
        assert sent.info["duration"] == 240


async def test_precise_request_does_not_silently_use_fast_route(upstream):
    qq = _qq()
    result = await images.generate_image(_ctx(qq), "用 Sunburst 精修", variant="precise")
    assert "工具不可用" in str(result)
    assert "image_precise" in str(result)
    assert upstream.seen == []
    assert _sent(qq) == []


async def test_gif_reference_edit_uses_native_frame_options(snapshot):
    from yggdrasil.llm.images import ImageOptions

    base = "https://gateway.example/v1"
    provider = runtime.ProviderInfo(1, "gateway", base, None, {}, True, ())
    snapshot(
        providers={1: provider}, routes={"image": runtime.Route("image", 1, "gpt-image-2.6-flare", {}, None, None, {})}
    )
    upstream = Routes(
        {
            base + "/images/edits": httpx.Response(
                200, json={"output_format": "gif", "data": [{"b64_json": base64.b64encode(_animation()).decode()}]}
            )
        }
    )
    async with upstream.client() as client:
        result = await registry.generate_images(
            "让参考图动起来",
            references=[(png(), "image/png")],
            client=client,
            options=ImageOptions(output_format="gif", frame_count=4, frame_duration_ms=200),
        )
    request = upstream.seen[0]
    assert b'name="image"' in request.content
    assert b'name="output_format"\r\n\r\ngif' in request.content
    assert b'name="frame_count"\r\n\r\n4' in request.content
    assert b'name="frame_duration_ms"\r\n\r\n200' in request.content
    assert result.images[0][1] == "image/gif"


async def test_tool_tells_chat_model_which_tiers_are_configured(upstream):
    from yggdrasil.agent.tools import tools_for

    definition = await tools_for(["generate_image"])[0].prepare_tool_def(_ctx(_qq()))
    assert definition is not None
    assert definition.description is not None
    assert f"fast={MODEL}" in definition.description
    assert "precise 未配置或已停用" in definition.description


async def test_bad_animation_defaults_fail_before_charging(snapshot):
    from yggdrasil.llm.images import ImageError

    base = "https://gateway.example/v1"
    provider = runtime.ProviderInfo(1, "gateway", base, None, {}, True, ())
    snapshot(
        providers={1: provider},
        routes={
            "image": runtime.Route(
                "image", 1, "gpt-image-2.6-flare", {"output_format": "gif", "frame_count": 100}, None, None, {}
            )
        },
    )
    upstream = Routes()
    async with upstream.client() as client:
        with pytest.raises(ImageError, match="图片输出参数无效"):
            await registry.generate_images("test", client=client)
    assert upstream.seen == []
