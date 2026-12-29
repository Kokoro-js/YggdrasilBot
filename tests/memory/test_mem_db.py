"""Memory pipelines and search against the local ParadeDB."""

import json
import re
from datetime import UTC, datetime, timedelta
from itertools import count

import pytest
from pydantic_ai.exceptions import ContentFilterError, IncompleteToolCall
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from sqlalchemy import select, update

from tests.support.db import insert_message
from tests.support.groups import fresh_group
from tests.support.models import override_models, prompt_of, streaming_model
from yggdrasil.core.db.models import Message, PipelineState, Topic, TopicMessage, UserProfile
from yggdrasil.core.db.session import get_session
from yggdrasil.domain.chat import history
from yggdrasil.domain.memory import glossary, privacy, profiles, search, topics
from yggdrasil.domain.memory.topics import archive_closed, consolidate_group
from yggdrasil.qq.segments import mention as mention_seg
from yggdrasil.qq.segments import text as text_seg

pytestmark = pytest.mark.db

SEARCH_GROUP, OTHER_GROUP, TOPIC_GROUP = fresh_group(), fresh_group(), fresh_group()
PROFILE_GROUP, GLOSSARY_GROUP = fresh_group(), fresh_group()

_qq = count(5000)


async def _insert(group_id: int, user_id: int, text: str, *, ago: timedelta, recalled: bool = False) -> int:
    return await insert_message(
        group_id,
        text,
        user_id=user_id,
        sender_name=f"用户{user_id}",
        sent_at=datetime.now(UTC) - ago,
        qq_message_id=next(_qq),
        segments=[],
        recalled=recalled,
    )


async def test_search_history_bm25_scoping() -> None:
    m = timedelta(minutes=1)
    hike = await _insert(SEARCH_GROUP, 1, "周末一起去爬泰山吧", ago=30 * m)
    sunrise = await _insert(SEARCH_GROUP, 2, "泰山的日出真的很好看", ago=20 * m)
    await _insert(SEARCH_GROUP, 2, "泰山门票多少钱", ago=10 * m, recalled=True)
    await _insert(SEARCH_GROUP, 3, "今天中午吃什么", ago=5 * m)
    await _insert(OTHER_GROUP, 1, "泰山泰山泰山", ago=5 * m)

    hits = await search.search_history(SEARCH_GROUP, "泰山")
    assert {h.msg_id for h in hits} == {hike, sunrise}
    assert all(h.kind == "message" and h.sender_name for h in hits)

    only_user = await search.search_history(SEARCH_GROUP, "泰山", user_id=2)
    assert [h.msg_id for h in only_user] == [sunrise]
    recent_only = await search.search_history(SEARCH_GROUP, "泰山", since=datetime.now(UTC) - 25 * m)
    assert [h.msg_id for h in recent_only] == [sunrise]
    assert await search.search_history(SEARCH_GROUP, "   ") == []

    recent = await history.recent_messages(SEARCH_GROUP, limit=10)
    assert [v.text for v in recent] == ["周末一起去爬泰山吧", "泰山的日出真的很好看", "今天中午吃什么"]
    around = await history.messages_around(SEARCH_GROUP, sunrise, before=1, after=5)
    assert [v.id for v in around][:2] == [hike, sunrise]
    assert len(around) == 3
    found = await history.find_by_qq_id(SEARCH_GROUP, recent[1].qq_message_id)
    assert found is not None
    assert found.id == sunrise


async def test_search_history_for_a_person_covers_what_mentions_and_replies_to_them() -> None:
    m, now = timedelta(minutes=1), datetime.now(UTC)

    async def say(user_id: int, text: str, ago: timedelta, qq: int, *, at: int = 0, reply: int | None = None) -> int:
        segments = [mention_seg(at), text_seg(text)] if at else None
        return await insert_message(
            SEARCH_GROUP,
            text,
            user_id=user_id,
            sent_at=now - ago,
            qq_message_id=qq,
            segments=segments,
            reply_to_qq_id=reply,
        )

    await say(1, "很久以前也去过泰山", timedelta(days=30), 7009)
    said = await say(1, "泰山我去过两次", 50 * m, 7001)
    mentioned = await say(2, "@老王 泰山好玩吗", 40 * m, 7002, at=1)
    replied = await say(3, "泰山人太多了", 30 * m, 7003, reply=7001)
    await say(3, "泰山门票涨价了", 20 * m, 7004)
    await say(2, "@小李 泰山见", 15 * m, 7005, at=3)
    await say(3, "泰山下雪了", 12 * m, 7006, reply=7002)
    # QQ ids repeat over time: 7009 from a month ago is not what this one replies to.
    await say(3, "泰山的日出", 10 * m, 7010, reply=7009)
    lunch = await say(1, "中午吃什么", 5 * m, 7007)

    hits = await search.search_history(SEARCH_GROUP, "泰山", user_id=1, since=now - timedelta(days=1))
    assert {h.msg_id for h in hits} == {said, mentioned, replied}

    newest = await search.search_history(SEARCH_GROUP, "", user_id=1, since=now - timedelta(days=1))
    assert [h.msg_id for h in newest] == [lunch, replied, mentioned, said]
    capped = await search.search_history(SEARCH_GROUP, "", user_id=1, until=now - 6 * m, top_k=2)
    assert [h.msg_id for h in capped] == [replied, mentioned]
    assert await search.search_history(SEARCH_GROUP, "") == []


def _segmenting_model(bogus_topic: int) -> FunctionModel:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = prompt_of(messages)
        ids = [int(i) for i in re.findall(r"^#(\d+) ", prompt, re.M)]
        ops = [
            {
                "op": "new",
                "title": "爬山计划",
                "summary": "大家讨论周末去爬山",
                "keywords": ["爬山"],
                "participants": [1, 2, 424242],
                "message_ids": [*ids[:3], 999_999_999],
            },
            {"op": "continue", "topic_id": bogus_topic, "message_ids": ids[3:]},
        ]
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, json.dumps({"ops": ops}))])

    return streaming_model(respond)


async def test_consolidation_validates_ops_closes_and_archives(group_settings) -> None:
    memory = {"topic_min_new_messages": 3, "topic_close_after_minutes": 60}
    # The topic below ends up with 3 messages from 2 people: exactly at the message threshold, so it stays visible.
    group_settings(
        {TOPIC_GROUP: {"memory": memory | {"topic_archive_below_messages": 3, "topic_archive_below_participants": 3}}}
    )
    h = timedelta(hours=1)
    ids = [
        await _insert(TOPIC_GROUP, 1, "周末去爬山吗", ago=3 * h),
        await _insert(TOPIC_GROUP, 2, "好啊去哪座山", ago=3 * h - timedelta(minutes=1)),
        await _insert(TOPIC_GROUP, 1, "香山吧", ago=3 * h - timedelta(minutes=2)),
        await _insert(TOPIC_GROUP, 3, "我不去了", ago=3 * h - timedelta(minutes=3)),
    ]
    with override_models(memory_topic=_segmenting_model(bogus_topic=123_456_789)):
        stats = await consolidate_group(TOPIC_GROUP)
    assert stats["new"] == 1
    assert stats["continued"] == 0
    assert stats["closed"] == 1
    assert stats["archived"] == 0

    async with get_session() as session:
        topic = await session.scalar(select(Topic).where(Topic.group_id == TOPIC_GROUP))
        assert topic is not None
        linked = set(await session.scalars(select(TopicMessage.message_id).where(TopicMessage.topic_id == topic.id)))
        state = await session.get(PipelineState, ("topic", TOPIC_GROUP))
    assert linked == set(ids[:3])
    assert topic.participants == [1, 2]  # 424242 never spoke
    assert (topic.first_msg_id, topic.last_msg_id, topic.msg_count) == (ids[0], ids[2], 3)
    assert topic.status == "closed"
    assert state is not None
    assert state.last_msg_id == ids[-1]

    # A recall marks the topic dirty; recomputation drops the recalled message.
    async with get_session() as session:
        await session.execute(update(Message).where(Message.id == ids[2]).values(recalled=True))
        await session.execute(update(Topic).where(Topic.id == topic.id).values(dirty=True))

    def rewrite(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = prompt_of(messages)
        assert "香山吧" not in prompt
        args = {"title": "爬山", "summary": "讨论去哪座山", "keywords": ["山"]}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, json.dumps(args))])

    with override_models(memory_topic=streaming_model(rewrite)):
        stats = await consolidate_group(TOPIC_GROUP)
    assert stats["recomputed"] == 1
    async with get_session() as session:
        topic_id = topic.id
        topic = await session.get(Topic, topic_id)
        linked = set(await session.scalars(select(TopicMessage.message_id).where(TopicMessage.topic_id == topic_id)))
    assert topic is not None
    assert not topic.dirty
    assert linked == set(ids[:2])
    assert topic.msg_count == 2
    assert topic.title == "爬山"

    # The recall shrank it below the threshold; tidying archives it (and leaves open topics alone).
    async with get_session() as session:
        assert await archive_closed(session, TOPIC_GROUP) == 1
    async with get_session() as session:
        assert await session.scalar(select(Topic.status).where(Topic.id == topic_id)) == "archived"


async def test_consolidation_halves_windows_that_overflow_the_output(
    group_settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    group_settings({TOPIC_GROUP: {"memory": {"topic_min_new_messages": 3, "topic_window_messages": 8}}})
    monkeypatch.setattr(topics, "MIN_WINDOW_MESSAGES", 2)
    m = timedelta(minutes=1)
    ids = [await _insert(TOPIC_GROUP, 1 + i % 2, f"第{i}条", ago=(10 - i) * m) for i in range(8)]

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = prompt_of(messages)
        window = [int(i) for i in re.findall(r"^#(\d+) ", prompt, re.M)]
        if len(window) > fits:
            raise IncompleteToolCall("Model token limit (16384) exceeded while generating a tool call")
        op = {"op": "new", "title": "闲聊", "summary": "随便聊", "message_ids": window}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, json.dumps({"ops": [op]}))])

    async def watermark() -> int | None:
        async with get_session() as session:
            state = await session.get(PipelineState, ("topic", TOPIC_GROUP))
            return state.last_msg_id if state else None

    # Even the smallest window overflows: the error surfaces and nothing is skipped.
    fits = 1
    with override_models(memory_topic=streaming_model(respond)), pytest.raises(IncompleteToolCall):
        await consolidate_group(TOPIC_GROUP)
    assert await watermark() in (None, 0)

    # 8 messages overflow; halved windows of 4 fit and cover everything in order.
    fits = 4
    with override_models(memory_topic=streaming_model(respond)):
        stats = await consolidate_group(TOPIC_GROUP)
    assert (stats["messages"], stats["new"]) == (8, 2)
    assert await watermark() == ids[-1]
    async with get_session() as session:
        spans = (
            await session.execute(
                select(Topic.first_msg_id, Topic.last_msg_id).where(Topic.group_id == TOPIC_GROUP).order_by(Topic.id)
            )
        ).all()
    assert [tuple(s) for s in spans] == [(ids[0], ids[3]), (ids[4], ids[7])]


async def test_consolidation_gets_past_what_the_model_refuses(group_settings, monkeypatch: pytest.MonkeyPatch) -> None:
    memory = {"topic_min_new_messages": 3, "topic_window_messages": 8, "topic_close_after_minutes": 60}
    group_settings({TOPIC_GROUP: {"memory": memory | {"topic_archive_below_messages": 0}}})
    monkeypatch.setattr(topics, "MIN_WINDOW_MESSAGES", 2)
    h, m = timedelta(hours=1), timedelta(minutes=1)
    old = await _topic(TOPIC_GROUP, [await _insert(TOPIC_GROUP, 1, "旧话题的消息", ago=5 * h)], closed_ago=None)
    async with get_session() as session:
        first = await session.scalar(select(Topic.last_msg_id).where(Topic.id == old))
        session.add(PipelineState(pipeline="topic", group_id=TOPIC_GROUP, last_msg_id=first))
    asked: list[tuple[bool, list[int]]] = []
    refused: set[int] = set()

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = prompt_of(messages)
        window = [int(i) for i in re.findall(r"^#(\d+) ", prompt, re.M)]
        with_topics = f"话题 {old}「" in prompt
        asked.append((with_topics, window))
        if with_topics or refused & set(window):
            raise ContentFilterError("Content filter triggered. Finish reason: 'refusal'")
        op = {"op": "new", "title": "闲聊", "summary": "随便聊", "message_ids": window}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, json.dumps({"ops": [op]}))])

    async def linked() -> set[int]:
        async with get_session() as session:
            rows = await session.scalars(select(TopicMessage.message_id).join(Topic).where(Topic.id != old))
            return set(rows)

    # Refused only together with the open topic: nothing is lost, and the idle topic closes, so it is not shown again.
    ids = [await _insert(TOPIC_GROUP, 1 + i % 2, f"第{i}条", ago=(30 - i) * m) for i in range(4)]
    with override_models(memory_topic=streaming_model(respond)):
        stats = await consolidate_group(TOPIC_GROUP)
    assert (stats["messages"], stats["skipped"], stats["closed"]) == (4, 0, 1)
    assert [len(window) for with_topics, window in asked if not with_topics] == [4]
    assert await linked() == set(ids)

    # Refused on its own: only the smallest window around it is left out, what comes before and after is not.
    more = [await _insert(TOPIC_GROUP, 1 + i % 2, f"又{i}条", ago=(20 - i) * m) for i in range(8)]
    refused.add(more[3])
    with override_models(memory_topic=streaming_model(respond)):
        stats = await consolidate_group(TOPIC_GROUP)
    assert (stats["messages"], stats["skipped"]) == (6, 2)
    assert await linked() == set(ids + more) - {more[2], more[3]}
    async with get_session() as session:
        state = await session.get(PipelineState, ("topic", TOPIC_GROUP))
    assert state is not None
    assert state.last_msg_id == more[-1]


async def test_a_topic_whose_rewrite_is_refused_goes(group_settings) -> None:
    # It lost a message to a recall, which its summary may still tell.
    group_settings({TOPIC_GROUP: {"memory": {"topic_min_new_messages": 3}}})
    said = [await _insert(TOPIC_GROUP, 1, text, ago=timedelta(minutes=5)) for text in ("留下的", "撤回的")]
    topic_id = await _topic(TOPIC_GROUP, said, closed_ago=None)
    async with get_session() as session:
        await session.execute(update(Message).where(Message.id == said[1]).values(recalled=True))
        await session.execute(update(Topic).where(Topic.id == topic_id).values(dirty=True))
    with override_models(memory_topic=streaming_model(_refuse)):
        stats = await consolidate_group(TOPIC_GROUP)
    assert (stats["recomputed"], stats["deleted"]) == (0, 1)
    async with get_session() as session:
        assert await session.get(Topic, topic_id) is None


def _refuse(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
    raise ContentFilterError("Content filter triggered. Finish reason: 'refusal'")


async def _topic(group_id: int, msg_ids: list[int], *, closed_ago: timedelta | None) -> int:
    async with get_session() as session:
        sent = dict((await session.execute(select(Message.id, Message.sent_at).where(Message.id.in_(msg_ids)))).all())
        topic = Topic(
            group_id=group_id,
            title="话题",
            summary="摘要",
            keywords=[],
            participants=[1],
            start_at=min(sent.values()),
            end_at=max(sent.values()),
            first_msg_id=min(msg_ids),
            last_msg_id=max(msg_ids),
            msg_count=len(msg_ids),
            status="open" if closed_ago is None else "closed",
            closed_at=None if closed_ago is None else datetime.now(UTC) - closed_ago,
        )
        session.add(topic)
        await session.flush()
        session.add_all(TopicMessage(topic_id=topic.id, message_id=i) for i in msg_ids)
        return topic.id


async def test_profiles_consume_topics_in_close_order(group_settings) -> None:
    group_settings({PROFILE_GROUP: {"memory": {"profile_min_messages": 2}}})
    h, m = timedelta(hours=1), timedelta(minutes=1)
    # The climbing topic starts first (lower id) but is still open when the cat topic is consumed.
    climbing = await _topic(
        PROFILE_GROUP,
        [
            await _insert(PROFILE_GROUP, 1, "我在练攀岩", ago=5 * h),
            await _insert(PROFILE_GROUP, 1, "攀岩馆周末人多", ago=h),
        ],
        closed_ago=None,
    )
    await _topic(
        PROFILE_GROUP,
        [
            await _insert(PROFILE_GROUP, 1, "我养了一只猫", ago=4 * h),
            await _insert(PROFILE_GROUP, 1, "猫又打翻水杯", ago=3 * h),
        ],
        closed_ago=30 * m,
    )
    prompts: list[str] = []

    async def run() -> int:
        return await _profiled(prompts)

    assert await run() == 1
    assert "猫" in prompts[-1]
    assert "攀岩" not in prompts[-1]

    async with get_session() as session:
        await session.execute(
            update(Topic).where(Topic.id == climbing).values(status="closed", closed_at=datetime.now(UTC) - 10 * m)
        )
    assert await run() == 1
    assert "攀岩" in prompts[-1]
    assert "猫" not in prompts[-1]
    assert await run() == 0


async def test_a_refused_profile_update_keeps_the_profile_and_moves_on(group_settings) -> None:
    group_settings({PROFILE_GROUP: {"memory": {"profile_min_messages": 2}}})
    h, m = timedelta(hours=1), timedelta(minutes=1)
    async with get_session() as session:
        session.add(UserProfile(group_id=PROFILE_GROUP, user_id=1, summary="养猫的", interests=["猫"], traits=["细心"]))
    said = [await _insert(PROFILE_GROUP, 1, text, ago=3 * h) for text in ("被拒的一句", "被拒的两句")]
    await _topic(PROFILE_GROUP, said, closed_ago=30 * m)
    with override_models(memory_profile=streaming_model(_refuse)):
        assert (await profiles.update_group(PROFILE_GROUP))["failed"] == 0
    async with get_session() as session:
        profile = await session.get(UserProfile, (PROFILE_GROUP, 1))
    assert profile is not None
    assert (profile.summary, profile.interests, profile.traits) == ("养猫的", ["猫"], ["细心"])

    later = [await _insert(PROFILE_GROUP, 1, text, ago=h) for text in ("我在练攀岩", "攀岩馆周末人多")]
    await _topic(PROFILE_GROUP, later, closed_ago=10 * m)
    prompts: list[str] = []
    assert await _profiled(prompts) == 1
    assert "攀岩" in prompts[-1]
    assert "被拒的" not in prompts[-1]


async def _profiled(prompts: list[str]) -> int:
    """Run the profile job for the group; how many profiles it wrote. ``prompts`` gets what the model was shown."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompts.append(prompt_of(messages))
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, json.dumps({"summary": "群友"}))])

    with override_models(memory_profile=streaming_model(respond)):
        return (await profiles.update_group(PROFILE_GROUP))["updated"]


async def test_a_forgotten_profile_is_not_rebuilt_from_what_was_said_before(group_settings) -> None:
    # Until v0.10.33 forgetting deleted the row and its watermark with it: the next run read the whole history again.
    group_settings({PROFILE_GROUP: {"memory": {"profile_min_messages": 2}}})
    h, m = timedelta(hours=1), timedelta(minutes=1)
    cat = [
        await _insert(PROFILE_GROUP, 1, "我养了一只猫", ago=4 * h),
        await _insert(PROFILE_GROUP, 1, "猫又打翻水杯", ago=3 * h),
    ]
    await _topic(PROFILE_GROUP, cat, closed_ago=30 * m)
    prompts: list[str] = []

    await privacy.forget_user(PROFILE_GROUP, 1)
    await _asked_an_hour_ago()
    assert await _profiled(prompts) == 0

    # A topic that was open when he asked closes later: it holds what he said before and after.
    mixed = [
        await _insert(PROFILE_GROUP, 1, "我在练攀岩", ago=2 * h),
        await _insert(PROFILE_GROUP, 1, "换了新工作", ago=40 * m),
        await _insert(PROFILE_GROUP, 1, "新公司在上海", ago=35 * m),
    ]
    await _topic(PROFILE_GROUP, mixed, closed_ago=10 * m)
    assert await _profiled(prompts) == 1
    assert "换了新工作" in prompts[-1]
    assert "攀岩" not in prompts[-1]
    assert "猫" not in prompts[-1]


async def _asked_an_hour_ago() -> None:
    """Move the group's ``since`` an hour back, as if the members had asked then."""
    async with get_session() as session:
        await session.execute(
            update(UserProfile)
            .where(UserProfile.group_id == PROFILE_GROUP, UserProfile.since.is_not(None))
            .values(since=datetime.now(UTC) - timedelta(hours=1))
        )


async def test_an_opt_out_outlives_a_forgotten_profile_and_coming_back_starts_from_now(group_settings) -> None:
    group_settings({PROFILE_GROUP: {"memory": {"profile_min_messages": 2}}})
    h, m = timedelta(hours=1), timedelta(minutes=1)
    prompts: list[str] = []

    # He opted out and then had the profile deleted (the console's delete, 忘记我, clear_profile): still opted out,
    # also for what he says afterwards.
    await privacy.set_opt_out(PROFILE_GROUP, 1, True)
    await privacy.forget_user(PROFILE_GROUP, 1)
    await _asked_an_hour_ago()
    later = [
        await _insert(PROFILE_GROUP, 1, "换了新工作", ago=40 * m),
        await _insert(PROFILE_GROUP, 1, "在上海", ago=35 * m),
    ]
    await _topic(PROFILE_GROUP, later, closed_ago=10 * m)
    assert await _profiled(prompts) == 0

    # Another member opts out and comes back: what she said in between stays out.
    between = [
        await _insert(PROFILE_GROUP, 2, "我养了一只猫", ago=4 * h),
        await _insert(PROFILE_GROUP, 2, "猫", ago=3 * h),
    ]
    await _topic(PROFILE_GROUP, between, closed_ago=30 * m)
    await privacy.set_opt_out(PROFILE_GROUP, 2, True)
    await privacy.set_opt_out(PROFILE_GROUP, 2, False)
    assert await _profiled(prompts) == 0
    assert prompts == []


async def test_glossary_mining_catches_up_past_one_batch(group_settings, monkeypatch: pytest.MonkeyPatch) -> None:
    group_settings({GLOSSARY_GROUP: {}})
    monkeypatch.setattr(glossary, "MINE_BATCH", 4)
    monkeypatch.setattr(glossary, "MINE_MIN_MESSAGES", 2)
    # Two full batches, then a partial one that is still mined.
    ids = [
        await _insert(GLOSSARY_GROUP, 1 + i % 5, f"今晚开黑吗 第{i}局", ago=timedelta(minutes=20 - i))
        for i in range(11)
    ]
    await glossary.mine_group(GLOSSARY_GROUP)
    async with get_session() as session:
        state = await session.get(PipelineState, ("glossary", GLOSSARY_GROUP))
    assert state is not None
    assert state.last_msg_id == ids[-1]
