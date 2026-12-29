"""Sticker collection (ingest -> stickers / usage / blobs) and vision tagging, against the local database."""

import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from sqlalchemy import select

from tests.support.files import color_of, png
from tests.support.groups import fresh_group
from tests.support.models import override_models, streaming_model
from yggdrasil.core.db.models import Sticker, StickerBlob, StickerUsage, TranscriptBlob
from yggdrasil.core.db.session import get_session
from yggdrasil.core.errors import ToolError
from yggdrasil.core.runtime import Snapshot
from yggdrasil.domain.chat.writer import IncomingMessage, IngestWriter
from yggdrasil.domain.stickers import collect, tagging
from yggdrasil.domain.stickers.collect import COLLECTOR, TOO_LARGE, PendingFetch
from yggdrasil.domain.transcript import store
from yggdrasil.domain.transcript.notes import Blob, blob_id

pytestmark = pytest.mark.db

GROUP_A, GROUP_B = fresh_group(), fresh_group()
PNG = png(size=(4, 3))


def _sticker_seg(ref: str) -> dict[str, Any]:
    data = {"ref": f"res-{ref}", "url": f"https://example.com/{ref}", "summary": "[动画表情]", "sticker": True}
    return {"type": "image", "data": data | {"sha1": ref}}


def _msg(group_id: int, *segments: dict[str, Any], is_self: bool = False) -> IncomingMessage:
    return IncomingMessage(
        group_id=group_id,
        user_id=10001,
        qq_message_id=uuid.uuid4().int % 2**31,
        message_seq=None,
        sent_at=datetime.now(UTC),
        sender_name="tester",
        segments=list(segments),
        is_self=is_self,
    )


def _sha1() -> str:
    return uuid.uuid4().hex + uuid.uuid4().hex[:8]


@pytest.fixture
def fetches(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Any]]:
    """Downloads by ref; an entry's queued outcomes are consumed in order (bytes or an exception), default a PNG."""
    plan: dict[str, list[Any]] = {"calls": []}

    async def fetch(item: PendingFetch) -> bytes:
        ref = item.media_ref.removeprefix("res-")
        plan["calls"].append(ref)
        queued = plan.get(ref) or []
        outcome = queued.pop(0) if queued else PNG
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(collect, "fetch_image", fetch)
    return plan


async def _sticker(ref: str) -> Sticker:
    async with get_session() as session:
        st = await session.scalar(select(Sticker).where(Sticker.ref == ref))
    assert st is not None
    return st


async def _ingest(*messages: IncomingMessage) -> None:
    writer = IngestWriter(hooks=[collect.ingest_hook])
    for m in messages:
        writer.submit(m)
    await writer.flush()
    await COLLECTOR.drain()


async def test_sightings_count_per_group_and_the_image_is_saved_once(fetches: dict[str, list[Any]]) -> None:
    x = _sha1()
    package, emoji = _sha1(), _sha1()  # market face ids
    market = {
        "type": "market_face",
        "data": {"emoji_package_id": package, "emoji_id": emoji, "key": "k", "summary": "[吃瓜]", "url": ""},
    }
    await _ingest(
        _msg(GROUP_A, _sticker_seg(x)),
        _msg(GROUP_A, _sticker_seg(x), market),
        _msg(GROUP_B, _sticker_seg(x)),
        _msg(GROUP_B, _sticker_seg(x), is_self=True),  # the bot's own messages are not sightings
    )
    st = await _sticker(x)
    assert (st.kind, st.status, st.seen_count, st.mime, st.width, st.height) == (
        "image",
        "untagged",
        3,
        "image/png",
        4,
        3,
    )
    async with get_session() as session:
        usage = dict(
            (
                await session.execute(
                    select(StickerUsage.group_id, StickerUsage.count).where(StickerUsage.sticker_id == st.id)
                )
            ).all()
        )
        assert await session.scalar(select(StickerBlob.data).where(StickerBlob.sticker_id == st.id)) == PNG
        face = await session.scalar(select(Sticker).where(Sticker.ref == f"{package}:{emoji}"))
    assert usage == {GROUP_A: 2, GROUP_B: 1}
    assert face is not None
    assert (face.kind, face.status, face.summary, face.emoji_id) == ("mface", "ready", "吃瓜", emoji)
    assert fetches["calls"] == [x]

    await _ingest(_msg(GROUP_B, _sticker_seg(x)))
    assert (await _sticker(x)).seen_count == 4
    assert fetches["calls"] == [x]  # already saved: no second download


@pytest.mark.parametrize("shown_first", [True, False])
async def test_a_sticker_a_run_showed_is_stored_once_and_still_found(
    fetches: dict[str, list[Any]], shown_first: bool
) -> None:
    ref, other, sha = _sha1(), png("blue", size=(300, 300)), blob_id(PNG)
    shown = {sha: Blob(PNG, "image/png"), blob_id(other): Blob(other, "image/png")}
    if shown_first:
        await store.store_blobs(shown)
    await _ingest(_msg(GROUP_A, _sticker_seg(ref)))
    await store.store_blobs(shown)
    async with get_session() as session:
        kept = set(await session.scalars(select(TranscriptBlob.sha256)))
    assert kept == {blob_id(other)}
    assert await store.blob(sha) == Blob(PNG, "image/png")
    found = await store.blob(blob_id(other))
    assert found is not None
    assert (found.mime, color_of(found.data)) == ("image/webp", "blue")
    assert await store.blob("not a hash") is None


async def test_failed_download_is_retried_on_the_next_sighting_but_an_oversized_one_is_not(
    fetches: dict[str, list[Any]],
) -> None:
    flaky, huge = _sha1(), _sha1()
    fetches[flaky] = [RuntimeError("link expired")]
    fetches[huge] = [ToolError("文件太大（超过 5MB）")]
    await _ingest(_msg(GROUP_A, _sticker_seg(flaky), _sticker_seg(huge)))
    assert ((await _sticker(flaky)).status, (await _sticker(huge)).error) == ("failed", TOO_LARGE)

    await _ingest(_msg(GROUP_A, _sticker_seg(flaky), _sticker_seg(huge)))
    assert (await _sticker(flaky)).status == "untagged"
    assert (await _sticker(huge)).status == "failed"
    assert fetches["calls"].count(flaky) == 2
    assert fetches["calls"].count(huge) == 1


def _model(answers: list[dict[str, Any] | Exception]) -> FunctionModel:
    """Answers one tagging call per entry (output tool arguments, or an exception to raise)."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, answer)])

    return streaming_model(respond)


async def _untagged(ref: str, seen: int = 1) -> None:
    async with get_session() as session:
        st = Sticker(kind="image", ref=ref, status="untagged", summary="动画表情", seen_count=seen)
        session.add(st)
        await session.flush()
        session.add(StickerBlob(sticker_id=st.id, data=PNG))


SAFE = {
    "description": "猫猫歪头",
    "ocr_text": " 啊？ ",
    "emotions": ["困惑", " ", "无语"],
    "usage": "看不懂时",
    "safe": True,
}
GORE = {"description": "血腥画面", "emotions": ["惊吓"], "usage": "不适合", "safe": False, "unsafe_category": "gore"}


async def test_tagging_fills_the_tags_and_only_flags_unsafe_stickers_by_default() -> None:
    cat, gore = _sha1(), _sha1()
    await _untagged(cat, 2)
    await _untagged(gore)
    with override_models(sticker=_model([SAFE, GORE])):
        assert await tagging.tag_pending() == {"tagged": 2, "unsafe": 1, "failed": 0}
    st = await _sticker(cat)
    assert (st.status, st.description, st.ocr_text, st.emotions, st.usage) == (
        "ready",
        "猫猫歪头",
        "啊？",
        ["困惑", "无语"],
        "看不懂时",
    )
    assert (st.enabled, st.unsafe_category) == (True, "")
    flagged = await _sticker(gore)
    assert (flagged.status, flagged.enabled, flagged.unsafe_category) == ("ready", True, "gore")


async def test_the_moderation_setting_disables_unsafe_stickers(snapshot: Callable[..., Snapshot]) -> None:
    snapshot(global_settings_doc={"moderation": {"disable_unsafe_stickers": True}})
    gore = _sha1()
    await _untagged(gore)
    with override_models(sticker=_model([GORE])):
        await tagging.tag_pending()
    st = await _sticker(gore)
    assert (st.enabled, st.unsafe_category) == (False, "gore")


async def test_tagging_gives_up_after_three_failures() -> None:
    broken = _sha1()
    await _untagged(broken)
    for expected in ("untagged", "untagged", "failed"):
        with override_models(sticker=_model([RuntimeError("model down")])):
            await tagging.tag_pending()
        assert (await _sticker(broken)).status == expected
    st = await _sticker(broken)
    assert (st.tag_attempts, st.error) == (3, "tagging: model down")
