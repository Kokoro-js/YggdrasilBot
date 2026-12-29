"""The picture index: messages -> pictures and copies -> vectors -> search, against the local database."""

import asyncio
import io
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from openai import APIStatusError, BadRequestError, RateLimitError
from PIL import Image
from sqlalchemy import func, select, update

from tests.support.agent import run_ctx
from tests.support.db import insert_message, unit_vector
from tests.support.files import color_of, png
from tests.support.groups import fresh_group
from tests.support.qq import FakeQQ
from yggdrasil.core.db.models import ChatImage, ChatImageBlob, ChatImageSighting, Message, Sticker, StickerBlob
from yggdrasil.core.db.partitions import ensure_month
from yggdrasil.core.db.session import get_session
from yggdrasil.core.errors import ToolError
from yggdrasil.core.runtime import Route
from yggdrasil.domain import media
from yggdrasil.domain.chat.writer import IncomingMessage, IngestWriter
from yggdrasil.domain.gallery import TASK, collect, index, search
from yggdrasil.domain.gallery.collect import FETCHER, Fetcher
from yggdrasil.domain.gallery.pictures import shrink
from yggdrasil.domain.media.handles import Handle
from yggdrasil.qq.model import QQError
from yggdrasil.runs.agent.tools.history import search_images

pytestmark = pytest.mark.db

GROUP, OTHER = fresh_group(), fresh_group()
NOW = datetime.now(UTC).replace(microsecond=0)
RED, GREEN, BLUE = "a" * 40, "b" * 40, "c" * 40
COLORS = {RED: "red", GREEN: "green", BLUE: "blue"}
AXES = {"red": 1.0, "green": 0.5, "blue": 0.0}  # each picture's cosine to the query "red"


def _image(sha1: str, *, sticker: bool = False) -> dict[str, Any]:
    data = {"ref": f"res-{sha1}", "url": f"https://qq.example.com/{sha1}", "summary": "[图片]"}
    return {"type": "image", "data": data | {"sticker": sticker, "sha1": sha1}}


async def _say(
    *segments: dict[str, Any], group: int = GROUP, user: int = 20001, ago: int = 0, is_self: bool = False
) -> int:
    """A member sends ``segments`` ``ago`` minutes ago, through the ingest writer; the message's row id."""
    writer = IngestWriter(hooks=[collect.ingest_hook])
    sent_at = NOW - timedelta(minutes=ago)
    async with get_session() as s:
        number = (await s.scalar(select(func.count()).select_from(Message)) or 0) + 1
    writer.submit(IncomingMessage(group, user, number, number, sent_at, f"群友{user}", list(segments), is_self))
    await writer.flush()
    async with get_session() as s:
        row = await s.scalar(select(Message.id).where(Message.group_id == group, Message.qq_message_id == number))
    assert row is not None
    return row


async def _row(sha1: str) -> ChatImage:
    async with get_session() as s:
        row = await s.scalar(select(ChatImage).where(ChatImage.sha1 == sha1))
    assert row is not None
    return row


async def _copies() -> set[str]:
    async with get_session() as s:
        return set(await s.scalars(select(ChatImage.sha1).join(ChatImageBlob)))


@pytest.fixture(autouse=True)
def route(snapshot: Callable[..., Any]) -> None:
    snapshot(routes={TASK: Route(TASK, 1, "wemm", {}, None, None, {})})


@pytest.fixture(autouse=True)
def qq(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """What QQ's links give, by url: the bytes, an exception, or by default the picture its sha1 stands for."""
    links: dict[str, Any] = {}

    async def download(url: str, _max: int, **_: Any) -> bytes:
        sha1 = url.rsplit("/", 1)[-1]
        found = links.get(url, png(COLORS[sha1], (40, 20)))
        if isinstance(found, Exception):
            raise found
        return found

    monkeypatch.setattr(media, "download", download)
    monkeypatch.setattr(collect.client, "connected", lambda: FakeQQ({"media_url": QQError("expired")}))
    return links


@pytest.fixture(autouse=True)
def model(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """The embedding model: it sees a picture's color, and its vectors lie at ``AXES`` to the word "red". Every
    request's inputs are kept."""
    requests: list[list[str]] = []

    async def embed_mixed(_task: str, inputs: list[str | bytes]) -> list[list[float]]:
        seen = [i if isinstance(i, str) else color_of(_exact(i)) for i in inputs]
        requests.append(seen)
        return [[*unit_vector(AXES[name]), 9.0] for name in seen]  # more dimensions than the column holds

    monkeypatch.setattr(index.registry, "embed_mixed", embed_mixed)
    return requests


def _exact(jpeg: bytes) -> bytes:
    """``jpeg`` with its color snapped back to the one it was made of."""
    pixel = Image.open(io.BytesIO(jpeg)).convert("RGB").getpixel((0, 0))
    assert isinstance(pixel, tuple)
    r, g, b = pixel
    return png("red" if r > 200 else "blue" if b > 200 else "green") if max(r, g, b) > 100 else png("black")


def _status(cls: type[APIStatusError], code: int) -> APIStatusError:
    response: Any = httpx.Response(code, request=httpx.Request("POST", "https://embed.example.com"))
    return cls("no", response=response, body=None)


# --- collecting ----------------------------------------------------------------------------------------------------


async def test_a_picture_is_stored_once_with_every_message_that_carried_it() -> None:
    await _say(_image(RED), ago=9)
    await _say(_image(RED), _image(RED), ago=5, group=OTHER)
    await _say(_image(RED), ago=1, is_self=True)
    await _say({"type": "image", "data": {"ref": "r", "url": "u", "sticker": False, "sha1": ""}})

    assert await FETCHER.fetch_batch() == 1
    row = await _row(RED)
    assert (row.status, row.width, row.height, row.frames) == ("cached", 40, 20, 1)
    assert (row.first_seen, row.last_seen) == (NOW - timedelta(minutes=9), NOW - timedelta(minutes=5))
    async with get_session() as s:
        assert await s.scalar(select(func.count()).select_from(ChatImage)) == 1
        assert set(await s.scalars(select(ChatImageSighting.group_id))) == {GROUP, OTHER}
    assert await FETCHER.fetch_batch() == 0


async def test_nothing_is_recorded_without_the_route(snapshot: Callable[..., Any]) -> None:
    snapshot(routes={})
    await _say(_image(RED))
    async with get_session() as s:
        assert await s.scalar(select(func.count()).select_from(ChatImage)) == 0


async def test_a_failed_download_is_tried_again_later_and_given_up_after_four(qq: dict[str, Any]) -> None:
    await _say(_image(RED), ago=5)
    qq[f"https://qq.example.com/{RED}"] = httpx.ConnectError("down")
    for attempt in range(1, 5):
        assert await FETCHER.fetch_batch() == 1
        assert await FETCHER.fetch_batch() == 0  # not due yet
        assert (await _row(RED)).attempts == attempt
        async with get_session() as s:
            await s.execute(update(ChatImage).values(retry_at=NOW - timedelta(days=1)))
    assert (await _row(RED)).status == "failed"

    # A newer message brings a link that works.
    del qq[f"https://qq.example.com/{RED}"]
    await _say(_image(RED), ago=1)
    assert await FETCHER.fetch_batch() == 1
    assert (await _row(RED)).status == "cached"


async def test_what_is_no_picture_is_not_tried_again(qq: dict[str, Any]) -> None:
    await _say(_image(RED))
    qq[f"https://qq.example.com/{RED}"] = b"<html>gone</html>"
    await FETCHER.fetch_batch()
    row = await _row(RED)
    assert (row.status, row.error) == ("failed", collect.UNREADABLE)


async def test_no_attempt_counts_while_qq_is_disconnected(monkeypatch: pytest.MonkeyPatch) -> None:
    await _say(_image(RED))
    monkeypatch.setattr(collect.client, "connected", lambda: None)
    assert await Fetcher().fetch_batch() == 0
    assert (await _row(RED)).attempts == 0


async def test_backfill_takes_recent_photos_and_every_sticker_and_can_run_twice() -> None:
    def at(days: int) -> datetime:
        return NOW.replace(day=1) - timedelta(days=days)

    await insert_message(GROUP, qq_message_id=1, sent_at=NOW - timedelta(days=2), segments=[_image(RED)])
    await insert_message(
        GROUP, qq_message_id=2, sent_at=NOW - timedelta(days=2), segments=[_image(BLUE)], recalled=True
    )
    old = [_image(BLUE), _image(GREEN, sticker=True)]
    async with get_session() as s:
        await ensure_month(await s.connection(), at(40).replace(day=1, hour=0, minute=0, second=0))
    await insert_message(GROUP, qq_message_id=3, sent_at=at(40), segments=old)

    for _ in range(2):
        assert [n async for n in collect.backfill(35)] == [2]
        async with get_session() as s:
            assert dict((await s.execute(select(ChatImage.sha1, ChatImage.status))).all()) == {
                RED: "pending",
                GREEN: "sticker",
            }
            assert await s.scalar(select(func.count()).select_from(ChatImageSighting)) == 2


# --- the worker ----------------------------------------------------------------------------------------------------


async def test_new_pictures_get_a_vector_once_and_again_for_a_new_model(
    model: list[list[str]], snapshot: Callable[..., Any]
) -> None:
    await _say(_image(RED), ago=2)
    await _say(_image(GREEN, sticker=True), ago=1)
    async with get_session() as s:
        sticker = Sticker(kind="image", ref=GREEN)
        s.add(sticker)
        await s.flush()
        s.add(StickerBlob(sticker_id=sticker.id, data=png("green")))
    await FETCHER.fetch_batch()

    assert await index.embed_pending() == 2
    assert await index.embed_pending() == 0
    assert model == [["green", "red"]]  # newest first; a sticker's picture is the one the sticker pool keeps

    snapshot(routes={TASK: Route(TASK, 1, "wemm-2", {}, None, None, {})})
    assert await search.vector_of((await _row(RED)).id) is None
    assert await index.embed_pending() == 2


async def test_a_picture_the_model_rejects_does_not_hold_up_the_others(monkeypatch: pytest.MonkeyPatch) -> None:
    for i, sha1 in enumerate((RED, GREEN, BLUE)):
        await _say(_image(sha1), ago=i)
    await FETCHER.fetch_batch()
    working = index.registry.embed_mixed

    async def picky(task: str, inputs: list[Any]) -> list[list[float]]:
        if any(color_of(_exact(i)) == "green" for i in inputs):
            raise _status(BadRequestError, 400)
        return await working(task, inputs)

    monkeypatch.setattr(index.registry, "embed_mixed", picky)
    assert await index.embed_pending() == 3
    assert await search.vector_of((await _row(RED)).id) is not None
    assert await search.vector_of((await _row(GREEN)).id) is None
    assert await index.embed_pending() == 0


async def test_an_outage_of_the_model_leaves_the_pictures_for_the_next_run(monkeypatch: pytest.MonkeyPatch) -> None:
    await _say(_image(RED))
    await FETCHER.fetch_batch()

    async def down(*_: Any) -> list[list[float]]:
        raise _status(RateLimitError, 429)

    with monkeypatch.context() as m:
        m.setattr(index.registry, "embed_mixed", down)
        with pytest.raises(RateLimitError):
            await index.embed_pending()
    assert await index.embed_pending() == 1


async def test_the_longest_unseen_copies_go_first_and_stay_searchable() -> None:
    for i, sha1 in enumerate((RED, GREEN, BLUE)):
        await _say(_image(sha1), ago=10 * i)
    await FETCHER.fetch_batch()
    await index.embed_pending()
    async with get_session() as s:
        sizes = dict((await s.execute(select(ChatImage.sha1, ChatImageBlob.size).join(ChatImageBlob))).all())

    assert await index.evict(sum(sizes.values())) == 0
    assert await index.evict(sizes[RED] + sizes[GREEN]) == 1
    assert await _copies() == {RED, GREEN}
    assert (await _row(BLUE)).status == "evicted"
    found, _ = await search.find(search.Scope(group_id=GROUP), unit_vector(0.0))
    assert found[0].sha1 == BLUE

    # Sent again: cached again, without a second vector.
    await _say(_image(BLUE))
    await FETCHER.fetch_batch()
    assert await _copies() == {RED, GREEN, BLUE}
    assert await index.embed_pending() == 0
    assert await index.evict(0) == 3


# --- searching -----------------------------------------------------------------------------------------------------


async def _indexed() -> dict[str, int]:
    """Red (twice, by two members), green (a sticker sent 3 days ago) and blue in the group; red in another group."""
    ids = {
        "red_first": await _say(_image(RED), user=20001, ago=60),
        "green": await _say(_image(GREEN, sticker=True), user=20002, ago=3 * 24 * 60),
        "blue": await _say(_image(BLUE), user=20001, ago=20),
        "red_again": await _say({"type": "text", "data": {"text": "又是这张"}}, _image(RED), user=20003, ago=10),
        "elsewhere": await _say(_image(RED), group=OTHER, user=20009, ago=5),
    }
    async with get_session() as s:
        sticker = Sticker(kind="image", ref=GREEN)
        s.add(sticker)
        await s.flush()
        s.add(StickerBlob(sticker_id=sticker.id, data=png("green")))
    await FETCHER.fetch_batch()
    await index.embed_pending()
    return ids


async def test_a_description_finds_the_groups_pictures_nearest_first_with_who_sent_them() -> None:
    ids = await _indexed()
    ctx = run_ctx(group_id=GROUP, user_id=20001)
    lines = str(await search_images(ctx, "red")).splitlines()

    assert lines[0].startswith("img#1 相似度 1.00，发过 2 次，最早 ")
    assert [f"#{ids['red_again']})" in lines[1], f"#{ids['red_first']})" in lines[2]] == [True, True]
    assert "20003" in lines[1]
    assert "又是这张" in lines[1]
    assert lines[3].startswith("img#2 相似度 0.50")
    assert len(lines) == 5  # blue has nothing to do with it; the other group's message stays there
    handle = ctx.deps.handles.get("img#1")
    assert handle is not None
    assert handle.data["sha1"] == RED


async def test_filters_and_recalls_narrow_what_is_found() -> None:
    ids = await _indexed()

    async def found(**scope: Any) -> dict[str, int]:
        pictures, total = await search.find(search.Scope(group_id=GROUP, **scope), unit_vector(1.0))
        assert total == len(pictures)
        return {COLORS[p.sha1]: p.times for p in pictures}

    assert await found() == {"red": 2, "green": 1, "blue": 1}
    assert await found(sticker=True) == {"green": 1}
    assert await found(sticker=False) == {"red": 2, "blue": 1}
    assert await found(user_id=20001) == {"red": 1, "blue": 1}
    assert await found(since=NOW - timedelta(days=1)) == {"red": 2, "blue": 1}
    assert await found(until=NOW - timedelta(minutes=30)) == {"red": 1, "green": 1}
    async with get_session() as s:
        await s.execute(update(Message).where(Message.id.in_([ids["blue"], ids["red_again"]])).values(recalled=True))
    assert await found() == {"red": 1, "green": 1}


async def test_a_picture_finds_its_own_earlier_messages() -> None:
    await _indexed()
    ctx = run_ctx(group_id=GROUP, user_id=20001)
    key = ctx.deps.handles.add("image", _image(RED)["data"])
    assert key is not None
    lines = str(await search_images(ctx, image=key, kind="photo")).splitlines()
    assert lines[0].startswith("img#1 相似度 1.00，发过 2 次")
    assert len(lines) == 3


async def test_the_search_wants_one_question_and_says_when_nothing_matches() -> None:
    ctx = run_ctx(group_id=GROUP, user_id=20001)
    assert "只能给一个" in str(await search_images(ctx))
    assert "只能给一个" in str(await search_images(ctx, "red", "img#1"))
    assert await search_images(ctx, "red") == "没有找到相关的图片"
    assert "私聊" in str(await search_images(run_ctx(group_id=None, user_id=20001), "red"))


async def test_a_search_does_not_wait_for_a_model_that_hangs(monkeypatch: pytest.MonkeyPatch) -> None:
    async def hang(*_: Any) -> list[list[float]]:
        await asyncio.Event().wait()
        raise AssertionError

    monkeypatch.setattr(index.registry, "embed_mixed", hang)
    monkeypatch.setattr(search, "_QUERY_TIMEOUT_S", 0.01)
    assert "没有响应" in str(await search_images(run_ctx(group_id=GROUP, user_id=20001), "red"))


async def test_a_picture_qq_deleted_opens_from_the_cache(qq: dict[str, Any]) -> None:
    await _say(_image(RED))
    await FETCHER.fetch_batch()
    url = f"https://qq.example.com/{RED}"
    qq[url] = httpx.HTTPStatusError("gone", request=httpx.Request("GET", url), response=httpx.Response(404))
    handle = Handle("img#1", "image", _image(RED)["data"])
    dead: list[Any] = [QQError("expired"), url]  # no new link, or the same dead one
    for answer in dead:
        blob, _ = await media.media_bytes(FakeQQ({"media_url": answer}), GROUP, 1, handle, 1 << 20)
        assert color_of(_exact(blob)) == "red"

    await index.evict(0)
    with pytest.raises(ToolError, match="过期"):
        await media.media_bytes(FakeQQ({"media_url": QQError("expired")}), GROUP, 1, handle, 1 << 20)


# --- the copies ----------------------------------------------------------------------------------------------------


def test_an_animation_is_cached_as_a_sheet_and_a_large_photo_smaller() -> None:
    frames = [Image.new("RGB", (60, 60), c) for c in ("red", "green", "blue")]
    out = io.BytesIO()
    frames[0].save(out, "GIF", save_all=True, append_images=frames[1:], duration=300)
    sheet = shrink(out.getvalue())
    assert (sheet.width, sheet.height, sheet.frames) == (60, 60, 3)
    assert Image.open(io.BytesIO(sheet.data)).size > (60, 60)

    photo = shrink(png("red", (4000, 1000)))
    assert (photo.width, photo.height) == (4000, 1000)
    assert Image.open(io.BytesIO(photo.data)).size == (1568, 392)
