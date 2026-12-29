"""Picture search in the admin API, and the sticker list ordered by what the pictures show."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from tests.support.db import insert_message, unit_vector
from tests.support.files import png
from tests.support.groups import fresh_group
from tests.support.qq import FakeQQ
from yggdrasil.app.admin import images
from yggdrasil.core.db.models import ChatImage, ChatImageBlob, ChatImageSighting, Sticker, StickerBlob
from yggdrasil.core.db.session import get_session
from yggdrasil.core.runtime import Route
from yggdrasil.domain import media
from yggdrasil.domain.gallery import TASK, index
from yggdrasil.qq.model import QQError

pytestmark = pytest.mark.db

GROUP = fresh_group()
NOW = datetime.now(UTC)


async def _picture(sha1: str, cos: float, *, ago: int, sticker: bool = False, copy: bytes | None = None) -> int:
    at = NOW - timedelta(minutes=ago)
    segment = {"type": "image", "data": {"ref": "r", "url": f"https://qq.example.com/{sha1}", "sha1": sha1}}
    await insert_message(GROUP, qq_message_id=ago, sent_at=at, segments=[segment])
    async with get_session() as s:
        image = ChatImage(sha1=sha1, url=f"https://qq.example.com/{sha1}", ref="r", first_seen=at, last_seen=at)
        image.status = "sticker" if sticker else "cached" if copy else "evicted"
        image.embed_model, image.embedding = "wemm", unit_vector(cos)
        s.add(image)
        await s.flush()
        s.add(ChatImageSighting(image_id=image.id, group_id=GROUP, qq_message_id=ago, sent_at=at, sticker=sticker))
        if copy:
            s.add(ChatImageBlob(image_id=image.id, size=len(copy), data=copy))
        return image.id


@pytest.fixture(autouse=True)
def model(snapshot: Callable[..., Any], monkeypatch: pytest.MonkeyPatch) -> None:
    async def embed_mixed(task: str, inputs: list[Any]) -> list[list[float]]:
        index.registry.route(task)  # raises without one
        return [unit_vector(1.0) for _ in inputs]

    snapshot(routes={TASK: Route(TASK, 1, "wemm", {}, None, None, {})})
    monkeypatch.setattr(index.registry, "embed_mixed", embed_mixed)


async def _ids(client: httpx.AsyncClient, **params: str | int) -> list[int]:
    r = await client.get("/api/images", params=params)
    assert r.status_code == 200, r.text
    return [item["id"] for item in r.json()["items"]]


async def test_pictures_are_listed_by_time_by_words_and_by_a_picture(client: httpx.AsyncClient) -> None:
    near, far, opposite = [
        await _picture(sha1 * 40, cos, ago=ago) for sha1, cos, ago in (("a", 0.9, 30), ("b", 0.4, 20), ("c", -0.9, 10))
    ]
    assert await _ids(client) == [opposite, far, near]
    assert await _ids(client, q="一只猫") == [near, far]
    assert (await _ids(client, like=far))[0] == far
    assert await _ids(client, group_id=GROUP + 1) == []
    page = (await client.get("/api/images", params={"limit": 1, "offset": 1})).json()
    assert ([i["id"] for i in page["items"]], page["total"]) == ([far], 3)


async def test_searching_without_the_route_says_so(client: httpx.AsyncClient, snapshot: Callable[..., Any]) -> None:
    snapshot(routes={})
    r = await client.get("/api/images", params={"q": "猫"})
    assert (r.status_code, "路由" in r.json()["detail"]) == (503, True)
    assert await _ids(client) == []


async def test_the_picture_comes_from_the_cache_then_from_qq_then_not_at_all(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept, gone = await _picture("a" * 40, 1.0, ago=2, copy=png("red")), await _picture("b" * 40, 1.0, ago=1)
    r = await client.get(f"/api/images/{kept}/image")
    assert (r.status_code, r.headers["content-type"], r.content) == (200, "image/png", png("red"))
    assert (await client.get(f"/api/images/{gone}/image")).status_code == 404

    async def download(*_: Any, **__: Any) -> bytes:
        return png("blue")

    monkeypatch.setattr(media, "download", download)
    monkeypatch.setattr(images.client, "connected", lambda: FakeQQ({"media_url": QQError("x")}))
    assert (await client.get(f"/api/images/{gone}/image")).content == png("blue")

    stats = (await client.get("/api/images/stats")).json()
    assert stats == {
        "total": 2,
        "indexed": 2,
        "pending": 0,
        "failed": 0,
        "cached": 1,
        "cached_bytes": len(png("red")),
    }


async def test_stickers_can_be_ordered_by_what_they_show(client: httpx.AsyncClient) -> None:
    ids = []
    for sha1, cos in (("a", 0.2), ("b", 0.8)):
        await _picture(sha1 * 40, cos, ago=ord(sha1), sticker=True)
        async with get_session() as s:
            sticker = Sticker(kind="image", ref=sha1 * 40, description="没有这个词", status="ready")
            s.add(sticker)
            await s.flush()
            s.add(StickerBlob(sticker_id=sticker.id, data=png()))
            s.add(Sticker(kind="image", ref=sha1 * 39 + "0", status="fetching"))  # no vector: left out
            ids.append(sticker.id)
    r = await client.get("/api/stickers", params={"q": "翻白眼的猫", "order": "similar"})
    assert ([i["id"] for i in r.json()["items"]], r.json()["total"]) == (ids[::-1], 2)
    assert (await client.get("/api/stickers", params={"q": "翻白眼的猫"})).json()["total"] == 0
