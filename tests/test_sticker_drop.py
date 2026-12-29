"""Sticker drops: the candidates (nearest to the chat, or the weighted sample), the gates and the decision
(``stickers.drop.maybe_drop``), sticker vectors, and the bot sending the queued pick as a sticker."""

import json
import random
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import fakeredis
import pytest
from sqlalchemy import select, update

from tests.support.db import insert_message, unit_vector
from tests.support.files import png
from tests.support.groups import fresh_group
from tests.support.qq import FakeQQ
from yggdrasil.core.db.models import MemoryVector, Message, Sticker, StickerBlob, StickerDrop, StickerUsage
from yggdrasil.core.db.session import get_session
from yggdrasil.core.runtime import GroupInfo, Route, Snapshot
from yggdrasil.domain.chat.writer import IncomingMessage
from yggdrasil.domain.stickers import drop, retrieval
from yggdrasil.llm import registry
from yggdrasil.llm.decisions import Answer, ChoiceAnswer, ChoiceQuestion, PredicateAnswer, RefusalAnswer
from yggdrasil.qq import client as qq_client
from yggdrasil.qq.model import Login, QQError

NOW = datetime(2026, 11, 19, 4, 0, tzinfo=UTC)  # 12:00 in Asia/Shanghai


def test_the_sample_favours_used_stickers_but_reaches_rare_ones_and_skips_repeats() -> None:
    rng = random.Random(1)
    draws = [drop.sample(["popular", "rare"], [drop.weight(200, 0), drop.weight(0, 0)], 1, rng)[0] for _ in range(4000)]
    share = draws.count("popular") / len(draws)
    assert 0.8 < share < 0.92  # weight 1 + ln(201) ≈ 6.3 against 1: about 86 %, not 99.5 % as raw counts would give

    # Sent twice by the bot this week: now rarer than a sticker nobody ever used.
    draws = [drop.sample(["repeat", "fresh"], [drop.weight(200, 2), drop.weight(0, 0)], 1, rng)[0] for _ in range(4000)]
    assert draws.count("repeat") < draws.count("fresh")

    picked = drop.sample(list(range(10)), [1.0] * 10, 6, rng)
    assert len(picked) == len(set(picked)) == 6


GROUP = fresh_group()
ON = {
    "enabled": True,
    "chance": 1.0,
    "min_fit": 0.5,
    "daily_max": 2,
    "min_gap_minutes": 15,
    "min_new_messages": 1,
    "group_only": True,
}


@pytest.fixture
async def stickers() -> list[int]:
    """Three sendable stickers the group has used, plus one disabled and one flagged unsafe; their ids (sendable
    first)."""
    async with get_session() as session:
        rows = [
            Sticker(
                kind="image",
                ref=uuid.uuid4().hex,
                status="ready",
                description=f"表情{i}",
                usage="接梗",
                enabled=i != 3,
                unsafe_category="sexual" if i == 4 else "",
            )
            for i in range(5)
        ]
        session.add_all(rows)
        await session.flush()
        for st in rows:
            session.add(StickerBlob(sticker_id=st.id, data=png(size=(4, 3))))
            session.add(StickerUsage(sticker_id=st.id, group_id=GROUP, count=5))
        return [st.id for st in rows]


class Decisions:
    def __init__(self) -> None:
        self.answers: list[dict[str, Any]] = []  # the model's answers, one per call, consumed in order
        self.requests: list[dict[str, Any]] = []


@pytest.fixture
def decisions(monkeypatch: pytest.MonkeyPatch) -> Decisions:
    made = Decisions()

    async def decide(task: str, state: Any, questions: dict[str, Any], **_: Any) -> registry.Decisions:
        assert task == drop.TASK
        made.requests.append({"state": state, "questions": questions})
        return registry.Decisions(made.answers.pop(0), "openrouter/typesafe/jev-1.14", 100, 0.00001)

    monkeypatch.setattr(registry, "decide", decide)
    return made


def _answers(fit: float, choice: str) -> dict[str, Answer]:
    return {
        "fit": PredicateAnswer(probability=fit),
        "pick": ChoiceAnswer(choice=choice, confidence=0.8, probabilities={choice: 0.9}),
    }


def _candidate_keys(request: dict[str, Any]) -> list[str]:
    pick = request["questions"]["pick"]
    assert isinstance(pick, ChoiceQuestion)
    return [k for k in pick.choices if k != "skip"]


def _install(snapshot: Callable[..., Snapshot], **sticker_drop: Any) -> None:
    route = Route(drop.TASK, 1, "typesafe/jev-1.14", {}, None, None, {})
    snapshot(
        routes={drop.TASK: route},
        groups={GROUP: GroupInfo(GROUP, "test", True, {})},
        global_settings_doc={"sticker_drop": ON | sticker_drop},
    )


async def _queued(r: fakeredis.FakeAsyncRedis) -> list[dict[str, Any]]:
    return [json.loads(x) for x in await r.lrange(drop.OUTBOX, 0, -1)]


async def _drops() -> list[StickerDrop]:
    async with get_session() as session:
        query = select(StickerDrop).where(StickerDrop.group_id == GROUP).order_by(StickerDrop.id)
        return list(await session.scalars(query))


@pytest.mark.db
async def test_a_fitting_moment_queues_a_pick_within_the_gap_and_the_daily_cap(
    stickers: list[int],
    decisions: Decisions,
    snapshot: Callable[..., Snapshot],
    fake_redis: fakeredis.FakeAsyncRedis,
) -> None:
    _install(snapshot, active_within_minutes=60)
    await insert_message(GROUP, "哈哈哈笑死", sent_at=NOW - timedelta(minutes=1))
    decisions.answers += [_answers(0.9, f"s{stickers[0]}"), _answers(0.9, f"s{stickers[1]}")]

    first = await drop.maybe_drop(GROUP, now=NOW)
    assert (first.outcome, first.sticker_id) == ("sent", stickers[0])
    [request] = decisions.requests
    # not the disabled one, nor the one flagged unsafe
    assert sorted(_candidate_keys(request)) == sorted(f"s{i}" for i in stickers[:3])
    assert "哈哈哈笑死" in request["state"]["群聊最近的消息"]

    assert (await drop.maybe_drop(GROUP, now=NOW + timedelta(minutes=10))).outcome == "gap"
    await insert_message(GROUP, "绷不住了", sent_at=NOW + timedelta(minutes=19))
    assert (await drop.maybe_drop(GROUP, now=NOW + timedelta(minutes=20))).outcome == "sent"
    assert (await drop.maybe_drop(GROUP, now=NOW + timedelta(minutes=40))).outcome == "capped"
    assert [(q["group_id"], q["sticker_id"]) for q in reversed(await _queued(fake_redis))] == [
        (GROUP, stickers[0]),
        (GROUP, stickers[1]),
    ]
    assert [(d.outcome, d.fit, d.sticker_id, sorted(d.candidates), d.cost) for d in await _drops()] == [
        ("sent", 0.9, stickers[0], sorted(stickers[:3]), 0.00001),
        ("sent", 0.9, stickers[1], sorted(stickers[:3]), 0.00001),
    ]


@pytest.mark.db
async def test_the_candidates_are_the_stickers_nearest_to_the_chat_less_the_ones_just_sent(
    stickers: list[int],
    decisions: Decisions,
    snapshot: Callable[..., Snapshot],
    search_space: int,
) -> None:
    far, near, mid = stickers[:3]
    async with get_session() as session:
        for sticker_id, cos in ((far, 0.2), (near, 0.9), (mid, 0.6), (stickers[4], 0.99)):  # the last one is unsafe
            vector = unit_vector(cos)
            session.add(
                MemoryVector(kind="sticker", ref_id=sticker_id, space_id=search_space, group_id=0, embedding=vector)
            )
    _install(snapshot, candidates=2, active_within_minutes=60)

    async def offered(minute: int, answers: dict[str, Any], seed: int) -> list[str]:
        await insert_message(GROUP, "笑死", sent_at=NOW + timedelta(minutes=minute, seconds=-30))
        decisions.answers.append(answers)
        await drop.maybe_drop(GROUP, now=NOW + timedelta(minutes=minute), rng=random.Random(seed))
        return _candidate_keys(decisions.requests[-1])

    assert await offered(0, _answers(0.9, f"s{near}"), seed=0) == [f"s{near}", f"s{mid}"]  # nearest first; sent
    # Sent once this week, it stays in with probability 0.2: seed 0 draws 0.84 first (out), seed 1 draws 0.13 (in).
    assert await offered(20, _answers(0.1, f"s{mid}"), seed=0) == [f"s{mid}", f"s{far}"]
    assert await offered(25, _answers(0.1, f"s{near}"), seed=1) == [f"s{near}", f"s{mid}"]
    assert (await _drops())[0].candidates == [near, mid]


@pytest.mark.db
async def test_without_usable_vectors_the_candidates_are_the_weighted_sample(
    stickers: list[int],
    decisions: Decisions,
    snapshot: Callable[..., Snapshot],
    search_space: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install(snapshot, candidates=2, chance=0.0, active_within_minutes=60)

    async def offered(minute: int) -> set[str]:
        await insert_message(GROUP, "笑死", sent_at=NOW + timedelta(minutes=minute, seconds=-30))
        decisions.answers.append(_answers(0.55, f"s{stickers[0]}"))  # below sure_fit: the dice (chance 0) holds it
        await drop.maybe_drop(GROUP, now=NOW + timedelta(minutes=minute))
        return set(_candidate_keys(decisions.requests[-1]))

    sendable = {f"s{i}" for i in stickers[:3]}
    first = await offered(0)  # no sticker has a vector yet
    assert len(first) == 2
    assert first < sendable

    assert (await retrieval.embed_pending())["embedded"] == len(stickers)  # every tagged sticker, sendable or not
    async with get_session() as session:
        embedded = await session.scalars(
            select(MemoryVector.ref_id).where(MemoryVector.kind == "sticker", MemoryVector.space_id == search_space)
        )
        assert set(embedded) == set(stickers)

    async def down(texts: list[str], **_: Any) -> list[list[float]]:
        raise TimeoutError

    monkeypatch.setattr(registry, "embed", down)  # an embedding outage does not stop the drops
    second = await offered(5)
    assert len(second) == 2
    assert second < sendable


@pytest.mark.db
async def test_a_decision_waits_for_enough_new_messages_from_members(
    stickers: list[int],
    decisions: Decisions,
    snapshot: Callable[..., Snapshot],
) -> None:
    _install(snapshot, min_new_messages=2, chance=0.0, active_within_minutes=60)
    await insert_message(GROUP, "一", sent_at=NOW - timedelta(minutes=3))
    await insert_message(GROUP, "[bot 的回答]", user_id=10000, sent_at=NOW - timedelta(minutes=2))
    async with get_session() as session:  # the bot's own message doesn't count
        bot_message = (Message.group_id == GROUP) & (Message.user_id == 10000)
        await session.execute(update(Message).where(bot_message).values(is_self=True))
    assert (await drop.maybe_drop(GROUP, now=NOW)).outcome == "quiet"

    await insert_message(GROUP, "二", sent_at=NOW - timedelta(minutes=1))
    decisions.answers.append(_answers(0.55, f"s{stickers[0]}"))
    assert (await drop.maybe_drop(GROUP, now=NOW)).outcome == "dice"  # decided (chance 0): no send, no gap
    assert (await drop.maybe_drop(GROUP, now=NOW + timedelta(minutes=5))).outcome == "quiet"
    assert len(decisions.requests) == 1


@pytest.mark.db
@pytest.mark.parametrize(
    ("fit", "pick", "outcome"),
    [
        (0.61, None, "sent"),  # above sure_fit it goes out without the dice, which never let one through here
        (0.6, None, "dice"),
        (0.3, None, "unfit"),
        (0.9, "s999999999", "refused"),  # not one of the candidates
        (None, None, "refused"),  # the model answered neither question
    ],
)
async def test_only_a_fit_above_sure_fit_goes_out_without_the_dice(
    fit: float | None,
    pick: str | None,
    outcome: str,
    stickers: list[int],
    decisions: Decisions,
    snapshot: Callable[..., Snapshot],
    fake_redis: fakeredis.FakeAsyncRedis,
) -> None:
    _install(snapshot, chance=0.0)
    await insert_message(GROUP, "笑死", sent_at=NOW - timedelta(minutes=1))
    refusal: dict[str, Answer] = {"fit": RefusalAnswer(), "pick": RefusalAnswer()}
    decisions.answers.append(refusal if fit is None else _answers(fit, pick or f"s{stickers[0]}"))

    assert (await drop.maybe_drop(GROUP, now=NOW)).outcome == outcome
    assert len(await _queued(fake_redis)) == (outcome == "sent")
    assert [d.outcome for d in await _drops()] == [outcome]  # a decision that sends nothing is still on record


@pytest.mark.db
async def test_a_quiet_chat_or_a_disabled_feature_costs_no_model_call(
    stickers: list[int],
    decisions: Decisions,
    snapshot: Callable[..., Snapshot],
    fake_redis: fakeredis.FakeAsyncRedis,
) -> None:
    await insert_message(GROUP, "晚安", sent_at=NOW - timedelta(minutes=30))
    _install(snapshot)
    assert (await drop.maybe_drop(GROUP, now=NOW)).outcome == "idle"
    _install(snapshot, enabled=False)
    assert (await drop.maybe_drop(GROUP, now=NOW)).outcome == "off"
    assert decisions.requests == []
    assert await _queued(fake_redis) == []
    assert await _drops() == []


@pytest.mark.db
async def test_the_bot_sends_a_fresh_pick_as_a_sticker_and_skips_a_stale_one(
    stickers: list[int],
    snapshot: Callable[..., Snapshot],
    recorded: list[IncomingMessage],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install(snapshot)
    qq = FakeQQ({"login": Login(10000, "Ygg"), "message": QQError("not found")})
    monkeypatch.setattr(qq_client, "connected", lambda: qq)

    await drop._deliver({"group_id": GROUP, "sticker_id": stickers[0], "at": time.time() - drop.MAX_AGE_S - 1})
    assert qq.called("send") == []

    await drop._deliver({"group_id": GROUP, "sticker_id": stickers[0], "at": time.time()})
    [sent] = qq.called("send")
    assert sent["group_id"] == GROUP
    [segment] = sent["segments"]
    assert segment["type"] == "image"
    assert segment["data"]["sticker"] is True
    assert segment["data"]["uri"].startswith("base64://")
    assert [m.is_self for m in recorded] == [True]
