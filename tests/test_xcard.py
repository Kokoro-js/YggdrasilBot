"""``xgg <link>``: what goes out, and what must not when the model or the provider's classifier refuses a post."""

import io
from collections.abc import Callable
from typing import Any

import av
import pytest
from PIL import Image
from pydantic_ai.exceptions import ContentFilterError
from pydantic_ai.messages import BinaryContent, ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo

from tests.support.groups import fresh_group
from tests.support.qq import FakeQQ, incoming
from tests.support.run import Script, quiet_ports
from yggdrasil.config import APP_CONFIG
from yggdrasil.delivery import send
from yggdrasil.ingest.normalize import card_text, normalize
from yggdrasil.media import gif
from yggdrasil.qq import segments as seg
from yggdrasil.qq.model import Login, Message, Sender
from yggdrasil.runtime import Snapshot
from yggdrasil.settings import Settings
from yggdrasil.tools import x
from yggdrasil.triggers.index import Resolved
from yggdrasil.xcard import card, content
from yggdrasil.xcard import run as xcard

GROUP, SELF, ALICE = fresh_group(), 10001, 20001
PID = "2114311011561812476"
XGG = Resolved("xcard", 1, "", (), "quoted_or_self", 0, False)


def _picture() -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (40, 30), "red").save(out, "PNG")
    return out.getvalue()


def _post() -> x.Post:
    moving = x.Media("gif", "https://pbs.twimg.com/t.jpg", video="https://video.twimg.com/t.mp4")
    return x.Post(
        id=PID,
        author="Tristan",
        handle="tristan",
        text="secret main text",
        media=[moving, moving],
        quote=x.Post(id="2114311011561812000", author="Bob", handle="bob", text="quoted text"),
        thread=[
            x.Post(id="2114311011561811000", author="Carol", handle="carol", text="what came before"),
            x.Post(id="2114311011561813000", author="Tristan", handle="tristan", text="what came after"),
        ],
    )


class Sent:
    def __init__(self) -> None:
        self.html = ""
        self.recorded: list[list[dict[str, Any]]] = []
        self.finished: list[tuple[str, str | None]] = []


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch, snapshot: Callable[..., Snapshot]) -> Sent:
    snapshot()
    out = Sent()

    async def read_post(_pid: str, _api: Any) -> x.Post:
        return _post()

    async def download(url: str, _limit: int, **_: Any) -> bytes:
        return b"mp4" if url.endswith(".mp4") else _picture()

    async def render(_kind: str, source: str, **_: Any) -> tuple[list[bytes], list[str]]:
        out.html = source
        return [_picture()], []

    async def keep_pictures(_pictures: list[bytes]) -> None:
        return None

    monkeypatch.setattr(APP_CONFIG, "render_url", "http://render")
    monkeypatch.setattr(x, "read_post", read_post)
    monkeypatch.setattr(card, "download", download)
    monkeypatch.setattr(xcard, "download", download)
    monkeypatch.setattr(xcard, "render", render)
    monkeypatch.setattr(gif, "from_video", lambda _data, _max_bytes: b"GIF89a")
    monkeypatch.setattr(send, "keep_pictures", keep_pictures)
    monkeypatch.setattr(send, "record_self", lambda *args: out.recorded.append(args[-1]))
    return out


async def _run(model: Any, sent: Sent) -> tuple[str, FakeQQ]:
    async def finish_row(_id: Any, status: str, error: str | None, *_a: Any, **_k: Any) -> None:
        sent.finished.append((status, error))

    qq = FakeQQ({"login": Login(SELF, "Yggdrasil")}, self_id=SELF)
    m = incoming(f"xgg https://x.com/tristan/status/{PID}", group_id=GROUP, user_id=ALICE, self_id=SELF, message_id=7)
    ports = quiet_ports(model, finish_row=finish_row)
    return await xcard.CardRun(qq, m, XGG, Settings(), PID, ports=ports).run(), qq


def _translated(translations: dict[int, str], refused: dict[int, str] | None = None) -> ToolCallPart:
    given = [{"n": n, "text": text} for n, text in translations.items()]
    return ToolCallPart(
        "final_result",
        {"translations": given, "refused": [{"post": p, "reason": why} for p, why in (refused or {}).items()]},
    )


async def test_the_card_shows_both_languages_and_a_quote_of_it_reads_them(sent: Sent) -> None:
    # The first answer forgets a text: the model is asked again instead of the card missing a translation.
    model = Script(_translated({1: "上文译文"}), _translated({1: "上文译文", 2: "主帖译文", 3: "引用译文"}))
    status, qq = await _run(model, sent)

    assert status == "ok"
    for shown in ("what came before", "上文译文", "secret main text", "主帖译文", "quoted text", "引用译文"):
        assert shown in sent.html
    assert "what came after" not in sent.html
    assert f"由 {Settings().persona.name} 渲染" in sent.html
    # The card, then its GIFs in one message.
    assert [sum(s["type"] == "image" for s in c["segments"]) for c in qq.called("send")] == [1, 2]
    first = sent.recorded[0]
    line = normalize(first).text
    assert "主帖译文" in line
    assert "secret main text" not in line  # the chat history has one line; the rest is for who quotes it
    assert all(words in card_text(first) for words in ("secret main text", "主帖译文", "引用译文", "上文译文"))


async def test_a_refused_post_shows_why_and_nothing_of_itself(sent: Sent) -> None:
    status, qq = await _run(Script(_translated({1: "上文译文"}, {2: "色情内容"})), sent)

    assert status == "ok"
    assert "模型拒绝翻译：色情内容" in sent.html
    assert "上文译文" in sent.html
    kept = normalize(sent.recorded[0]).text + card_text(sent.recorded[0])
    for hidden in ("secret main text", "quoted text"):
        assert hidden not in sent.html
        assert hidden not in kept  # or a chat request that quotes the card hands it to the model after all
    assert len(qq.called("send")) == 1  # its GIF stays out too


async def test_a_card_the_classifier_blocked_goes_out_without_the_posts(sent: Sent) -> None:
    def blocked(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise ContentFilterError("Content filter triggered. Finish reason: 'refusal'")

    status, qq = await _run(blocked, sent)

    assert status == "ok"
    assert "安全分类器拦截" in sent.html
    assert not any(words in sent.html for words in ("what came before", "secret main text", "quoted text"))
    assert len(qq.called("send")) == 1


async def test_every_picture_on_the_card_was_shown_to_the_model(sent: Sent, monkeypatch: pytest.MonkeyPatch) -> None:
    async def read_post(_pid: str, _api: Any) -> x.Post:
        post = _post()
        assert post.quote is not None
        for p in (post, post.quote, *post.thread):
            p.media = [x.Media("photo", f"https://pbs.twimg.com/{p.id}-{i}.jpg") for i in range(4)]
        return post

    monkeypatch.setattr(x, "read_post", read_post)
    model = Script(_translated({1: "一", 2: "二", 3: "三"}))
    await _run(model, sent)

    contents = [c for m in model.seen[0] for p in m.parts if isinstance(c := getattr(p, "content", None), list)]
    judged = [c for content in contents for c in content if isinstance(c, BinaryContent)]
    assert len(judged) == sent.html.count('<div class="photo">') == 1 + 4 + 1
    assert sent.html.count(">+3<") == 2  # the post above and the quoted one say what they leave out


def test_find_post_reads_the_command_then_the_quoted_message() -> None:
    link = f"https://x.com/tristan/status/{PID}?s=46"
    quoted = Message(5, GROUP, Sender(20009, "老王"), 1760000000, [seg.text(f"看这个 {link}")])
    assert xcard.find_post(incoming(f"xgg {link}", group_id=GROUP, user_id=ALICE), link) == PID
    assert xcard.find_post(incoming("xgg", group_id=GROUP, user_id=ALICE, reply=quoted), "") == PID
    assert xcard.find_post(incoming("xgg 123456", group_id=GROUP, user_id=ALICE), "123456") is None


def test_a_long_conversation_keeps_the_nearest_posts() -> None:
    post = _post()
    post.thread = [x.Post(id=str(n), author="a", handle="a", text=str(n)) for n in range(1, 6)]
    laid = content.lay_out(post)
    assert [e.post.id for e in laid.above] == ["3", "4", "5"]
    assert (laid.skipped_above, laid.more_below) == (2, 0)


def test_a_video_becomes_a_looping_gif_within_the_limit() -> None:
    out = io.BytesIO()
    with av.open(out, "w", format="mp4") as target:
        stream = target.add_stream("mpeg4", rate=30)
        stream.codec_context.width, stream.codec_context.height = 640, 360
        stream.codec_context.pix_fmt = "yuv420p"
        for i in range(30):
            frame = av.VideoFrame.from_image(Image.effect_noise((640, 360), 40 + i).convert("RGB"))
            target.mux(stream.encode(frame))
        target.mux(stream.encode(None))

    with Image.open(io.BytesIO(gif.from_video(out.getvalue()))) as full:
        assert (full.width, full.info["loop"]) == (480, 0)
        assert getattr(full, "n_frames", 1) > 10
    with Image.open(io.BytesIO(gif.from_video(out.getvalue(), max_bytes=1))) as small:
        assert small.width == 240
