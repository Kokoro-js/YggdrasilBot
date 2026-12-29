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
from yggdrasil.core.config import APP_CONFIG
from yggdrasil.core.runtime import Snapshot
from yggdrasil.core.settings import Settings
from yggdrasil.domain.delivery import send
from yggdrasil.domain.media import gif
from yggdrasil.domain.triggers.index import Resolved
from yggdrasil.qq import segments as seg
from yggdrasil.qq.model import Login, Message, Sender
from yggdrasil.qq.normalize import card_text, normalize
from yggdrasil.runs.linkcard import card, content
from yggdrasil.runs.linkcard import run as linkcard
from yggdrasil.tools.post import Block, Media, Post

GROUP, SELF, ALICE = fresh_group(), 10001, 20001
LINK = "https://x.com/tristan/status/2114311011561812476"
XGG = Resolved("linkcard", 1, "", (), "quoted_or_self", 0, False)


def _picture() -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (40, 30), "red").save(out, "PNG")
    return out.getvalue()


def _said(author: str, text: str) -> Post:
    avatar = f"https://pbs.twimg.com/{author}.jpg"
    return Post("x", LINK, author, handle=author.lower(), avatar=avatar, blocks=[Block("text", text)])


def _post() -> Post:
    moving = Media("gif", "https://pbs.twimg.com/t.jpg", video="https://video.twimg.com/t.mp4")
    post = _said("Tristan", "secret main text")
    post.media, post.quote, post.above = [moving, moving], _said("Bob", "quoted text"), [_said("Carol", "came before")]
    return post


class Sent:
    def __init__(self) -> None:
        self.post = _post()
        self.html = ""
        self.recorded: list[list[dict[str, Any]]] = []
        self.finished: list[tuple[str, str | None]] = []


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch, snapshot: Callable[..., Snapshot]) -> Sent:
    snapshot()
    out = Sent()

    async def read_post(_url: str) -> Post:
        return out.post

    async def download(url: str, _limit: int, **_: Any) -> bytes:
        return b"mp4" if url.endswith(".mp4") else _picture()

    async def render(_kind: str, source: str, **_: Any) -> tuple[list[bytes], list[str]]:
        out.html = source
        return [_picture()], []

    async def keep_pictures(_pictures: list[bytes]) -> None:
        return None

    monkeypatch.setattr(APP_CONFIG, "render_url", "http://render")
    monkeypatch.setattr(linkcard, "read_post", read_post)
    monkeypatch.setattr(card, "download", download)
    monkeypatch.setattr(linkcard, "download", download)
    monkeypatch.setattr(linkcard, "render", render)
    monkeypatch.setattr(gif, "from_video", lambda _data, _max_bytes: b"GIF89a")
    monkeypatch.setattr(send, "keep_pictures", keep_pictures)

    async def record(*args: Any) -> None:
        out.recorded.append(args[-1])

    monkeypatch.setattr(send, "record_self", record)
    return out


async def _run(model: Any, sent: Sent) -> tuple[str, FakeQQ]:
    async def finish_row(_id: Any, status: str, error: str | None, *_a: Any, **_k: Any) -> None:
        sent.finished.append((status, error))

    qq = FakeQQ({"login": Login(SELF, "Yggdrasil")}, self_id=SELF)
    m = incoming(f"xgg {LINK}", group_id=GROUP, user_id=ALICE, self_id=SELF, message_id=7)
    ports = quiet_ports(model, finish_row=finish_row)
    return await linkcard.CardRun(qq, m, XGG, Settings(), LINK, ports=ports).run(), qq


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
    for shown in ("came before", "上文译文", "secret main text", "主帖译文", "quoted text", "引用译文"):
        assert shown in sent.html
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
    assert sent.html.count('<img class="avatar"') == 1  # the post above; no model has seen the others
    assert len(qq.called("send")) == 1  # its GIF stays out too


async def test_a_gif_whose_cover_did_not_load_stays_out(sent: Sent, monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_covers(url: str, _limit: int, **_: Any) -> bytes:
        raise OSError(url)

    monkeypatch.setattr(card, "download", no_covers)
    status, qq = await _run(Script(_translated({1: "一", 2: "二", 3: "三"})), sent)

    assert status == "ok"
    assert len(qq.called("send")) == 1  # the model never saw what the GIFs show


async def test_a_card_the_classifier_blocked_goes_out_without_the_posts(sent: Sent) -> None:
    def blocked(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise ContentFilterError("Content filter triggered. Finish reason: 'refusal'")

    status, qq = await _run(blocked, sent)

    assert status == "ok"
    assert "安全分类器拦截" in sent.html
    assert not any(words in sent.html for words in ("came before", "secret main text", "quoted text"))
    assert len(qq.called("send")) == 1


async def test_every_picture_on_the_card_was_shown_to_the_model(sent: Sent) -> None:
    assert sent.post.quote is not None
    for p in (sent.post, sent.post.quote, *sent.post.above):
        p.media = [Media("photo", f"https://pbs.twimg.com/{p.author}-{i}.jpg") for i in range(4)]
    model = Script(_translated({1: "一", 2: "二", 3: "三"}))
    await _run(model, sent)

    contents = [c for m in model.seen[0] for p in m.parts if isinstance(c := getattr(p, "content", None), list)]
    judged = [c for content in contents for c in content if isinstance(c, BinaryContent)]
    assert len(judged) == sent.html.count('<div class="photo">') == 1 + 4 + 1
    assert sent.html.count(">+3<") == 2  # the post above and the quoted one say what they leave out


async def test_a_chinese_post_of_a_chinese_site_needs_no_model(sent: Sent) -> None:
    def never(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise AssertionError("a model was asked")

    sent.post = Post(
        "weibo", "https://weibo.com/1/Abc", "某人", blocks=[Block("text", "GPT-5.6 发布了 http://t.cn/A6")]
    )
    status, _ = await _run(never, sent)
    assert status == "ok"
    assert "发布了" in sent.html

    sent.post.blocks = [Block("text", "新しい図書館に行ってきました。とても広かったです。")]
    await _run(Script(_translated({1: "去了新图书馆，很大。"})), sent)
    assert "去了新图书馆，很大。" in sent.html


def test_find_link_reads_the_command_then_the_quoted_message() -> None:
    quoted = Message(5, GROUP, Sender(20009, "老王"), 1760000000, [seg.text(f"看这个 {LINK}?s=46")])
    key = "x:2114311011561812476"
    for words, reply in ((f"{LINK}?s=46", None), (LINK.removeprefix("https://"), None), ("", quoted)):
        found = linkcard.find_link(incoming(f"xgg {words}", group_id=GROUP, user_id=ALICE, reply=reply), words)
        assert found is not None
        assert found.key == key
    for words in ("123456", "和/或", "https://example.com/post/1", "https://x.com/tristan"):
        assert linkcard.find_link(incoming(f"xgg {words}", group_id=GROUP, user_id=ALICE), words) is None


def test_markdown_loses_its_marks_but_not_escaped_ones() -> None:
    text = r"**bold** and \*mypy\* at [https://a.example/x](https://a.example/x)"
    laid = content.lay_out(Post("reddit", LINK, "u/a", blocks=[Block("markdown", text)]))
    assert laid.main.parts[0].text == "bold and *mypy* at https://a.example/x"


def test_a_long_conversation_keeps_the_nearest_posts() -> None:
    post = _post()
    post.above = [_said("a", str(n)) for n in range(1, 6)]
    laid = content.lay_out(post)
    assert [e.parts[0].text for e in laid.above] == ["3", "4", "5"]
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
