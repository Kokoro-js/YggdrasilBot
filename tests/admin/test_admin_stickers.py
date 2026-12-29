"""Sticker browsing in the admin API against the local database."""

import uuid
from dataclasses import dataclass

import httpx
import pytest

from tests.support.groups import fresh_group
from yggdrasil.core.db.models import Group, Sticker, StickerBlob, StickerDrop, StickerUsage
from yggdrasil.core.db.session import get_session

pytestmark = pytest.mark.db

GROUP, NAMED_GROUP = fresh_group(), fresh_group()


@dataclass
class Rows:
    eyeroll: int
    gore: int
    pending: int
    failed: int


def _image(**kw: object) -> Sticker:
    return Sticker(kind="image", ref=uuid.uuid4().hex.upper(), summary="动画表情", **kw)


@pytest.fixture
async def rows() -> Rows:
    eyeroll = _image(status="ready", description="翻白眼", emotions=["无语", "很无奈"], mime="image/png")
    gore = _image(status="ready", description="血腥", ocr_text="放学别走", unsafe_category="gore")
    pending = _image(status="fetching")
    failed = _image(status="failed", error="too_large")
    async with get_session() as session:
        session.add(Group(group_id=NAMED_GROUP, name="测试群"))
        session.add_all([eyeroll, gore, pending, failed])
        await session.flush()
        session.add(StickerBlob(sticker_id=eyeroll.id, data=b"\x89PNG-bytes"))
        session.add(StickerUsage(sticker_id=eyeroll.id, group_id=GROUP, count=3))
        session.add(StickerUsage(sticker_id=eyeroll.id, group_id=NAMED_GROUP, count=5))
    return Rows(eyeroll.id, gore.id, pending.id, failed.id)


async def _ids(client: httpx.AsyncClient, **params: str | int) -> list[int]:
    r = await client.get("/api/stickers", params=params)
    assert r.status_code == 200
    return [item["id"] for item in r.json()["items"]]


async def test_search_matches_tag_substrings_and_image_text(client: httpx.AsyncClient, rows: Rows) -> None:
    assert await _ids(client, q="无奈") == [rows.eyeroll]  # partial tag
    assert await _ids(client, q="别走") == [rows.gore]


async def test_flagged_and_group_filters(client: httpx.AsyncClient, rows: Rows) -> None:
    assert await _ids(client, flagged="true") == [rows.gore]
    r = await client.get("/api/stickers", params={"group_id": GROUP})
    assert [(i["id"], i["group_count"]) for i in r.json()["items"]] == [(rows.eyeroll, 2)]


async def test_failed_stickers_are_hidden_unless_asked_for(client: httpx.AsyncClient, rows: Rows) -> None:
    shown = [rows.eyeroll, rows.gore, rows.pending]
    assert await _ids(client) == shown
    assert await _ids(client, status="failed") == [rows.failed]
    assert await _ids(client, include_failed="true") == [*shown, rows.failed]


async def test_detail_lists_each_group_most_used_first(client: httpx.AsyncClient, rows: Rows) -> None:
    r = await client.get(f"/api/stickers/{rows.eyeroll}")
    assert r.status_code == 200
    body = r.json()
    assert [(g["group_id"], g["group_name"], g["count"]) for g in body["groups"]] == [
        (NAMED_GROUP, "测试群", 5),
        (GROUP, "", 3),
    ]
    assert body["group_count"] == 2
    assert (await client.get(f"/api/stickers/{rows.failed}")).json()["error"] == "too_large"
    assert (await client.get("/api/stickers/0")).status_code == 404


async def test_image_is_served_from_the_saved_original(client: httpx.AsyncClient, rows: Rows) -> None:
    r = await client.get(f"/api/stickers/{rows.eyeroll}/image")
    assert (r.status_code, r.headers["content-type"], r.content) == (200, "image/png", b"\x89PNG-bytes")
    assert (await client.get(f"/api/stickers/{rows.pending}/image")).status_code == 404


async def test_drops_list_newest_first_with_the_pick_and_filter_by_outcome(
    client: httpx.AsyncClient, rows: Rows
) -> None:
    common = {"group_id": GROUP, "candidates": [rows.eyeroll, rows.gore], "last_message_id": 1, "model": "or/jev"}
    async with get_session() as session:
        session.add(StickerDrop(outcome="unfit", fit=0.2, sticker_id=rows.gore, input_tokens=7000, **common))
        await session.flush()
        session.add(
            StickerDrop(outcome="sent", fit=0.8, confidence=0.3, sticker_id=rows.eyeroll, cost=0.0003, **common)
        )
    r = await client.get("/api/stickers/drops", params={"group_id": GROUP})
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 2
    sent, unfit = body["items"]
    assert (sent["outcome"], sent["sticker_description"], sent["sticker_has_image"]) == ("sent", "翻白眼", True)
    assert (sent["candidate_count"], sent["cost"]) == (2, 0.0003)
    assert (unfit["outcome"], unfit["fit"], unfit["sticker_has_image"]) == ("unfit", 0.2, False)
    only = await client.get("/api/stickers/drops", params={"group_id": GROUP, "outcome": "unfit"})
    assert [i["outcome"] for i in only.json()["items"]] == ["unfit"]
