"""The ``memory`` skill (``agent.skills.memory``): a member changes only their own profile; topics, the glossary and
other members' profiles take a superuser. Every change is audited with the requester as actor."""

from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic_ai import RunContext
from sqlalchemy import delete, select

from tests.support.agent import run_ctx
from tests.support.db import purge_groups
from tests.support.groups import fresh_group
from yggdrasil import runtime
from yggdrasil.agent.deps import Deps
from yggdrasil.agent.skills import memory
from yggdrasil.agent.tools.base import ToolResult
from yggdrasil.db.models import ConfigAudit, GlossaryTerm, Topic, UserProfile, UserProfileFact
from yggdrasil.db.session import get_session
from yggdrasil.memory.common import topic_weight
from yggdrasil.memory.search import open_topics
from yggdrasil.settings import Settings

pytestmark = pytest.mark.db

GROUP, OTHER_GROUP = fresh_group(), fresh_group()
ROOT, ALICE, BOB = 90001, 20001, 20002
ACTORS = [f"qq:{uid}" for uid in (ROOT, ALICE, BOB)]
DENIED = "[工具错误] 没有权限"


def _topic(group_id: int, title: str) -> Topic:
    now = datetime.now(UTC)
    return Topic(
        group_id=group_id,
        title=title,
        summary=f"{title}的摘要",
        keywords=[],
        participants=[ALICE, BOB],
        start_at=now,
        end_at=now,
        first_msg_id=1,
        last_msg_id=1,
        msg_count=10,
        status="open",
    )


def _fact(text: str, **fields: Any) -> UserProfileFact:
    return UserProfileFact(group_id=GROUP, user_id=BOB, fact=text, **fields)


@pytest.fixture
async def rows(
    monkeypatch: pytest.MonkeyPatch, snapshot: Callable[..., runtime.Snapshot]
) -> AsyncIterator[dict[str, int]]:
    """A group with two open topics and Bob's profile of two facts (one archived); another group with one topic."""

    async def publish(_reason: str) -> None:
        return None

    monkeypatch.setattr(runtime, "publish_change", publish)
    snapshot(superusers=frozenset({ROOT}))
    started = datetime.now(UTC)
    await purge_groups(GROUP, OTHER_GROUP)
    made: dict[str, Any] = {
        "lunch": _topic(GROUP, "午饭"),
        "rust": _topic(GROUP, "Rust 报错"),
        "elsewhere": _topic(OTHER_GROUP, "别的群"),
        "job": _fact("在找数据爬虫岗", source_msg_ids=[1, 2], importance=3),
        "old": _fact("用 Arch Linux", source_msg_ids=[3], archived_at=started, archive_reason="cap"),
    }
    async with get_session() as s:
        s.add(UserProfile(group_id=GROUP, user_id=BOB, display_name="Bob", summary="在找数据爬虫岗"))
        s.add_all(made.values())
        await s.flush()
        ids = {key: row.id for key, row in made.items()}
    yield ids
    await purge_groups(GROUP, OTHER_GROUP)
    async with get_session() as s:
        await s.execute(delete(ConfigAudit).where(ConfigAudit.actor.in_(ACTORS), ConfigAudit.at >= started))


def _as(user_id: int, settings: Settings | None = None) -> RunContext[Deps]:
    return run_ctx(group_id=GROUP, user_id=user_id, settings=settings)


async def _said(call: Awaitable[ToolResult]) -> str:
    result = await call
    assert isinstance(result, str)
    return result


async def _facts(user_id: int) -> dict[str, UserProfileFact]:
    async with get_session() as s:
        found = await s.scalars(
            select(UserProfileFact).where(UserProfileFact.group_id == GROUP, UserProfileFact.user_id == user_id)
        )
        return {f.fact: f for f in found}


async def test_a_member_corrects_their_own_profile(rows: dict[str, int]) -> None:
    bob = _as(BOB)
    listed = await _said(memory.list_facts(bob))
    assert f"- {rows['job']}｜重要度 3｜在找数据爬虫岗" in listed
    assert "用 Arch Linux" not in listed  # archived facts are listed apart
    assert f"- {rows['old']}｜未评分｜用 Arch Linux" in await _said(memory.list_facts(bob, archived=True))

    rewritten = await _said(memory.save_fact(bob, "在找客户端逆向岗", fact_id=rows["job"]))
    assert rewritten == f"已改写事实 {rows['job']}：在找客户端逆向岗"
    assert "摘要：在找客户端逆向岗" in await _said(memory.edit_profile(bob, summary="在找客户端逆向岗"))
    assert "已记下事实" in await _said(memory.save_fact(bob, "  养了一只猫\n叫年糕 "))
    restored = await _said(memory.set_fact_status(bob, rows["old"], "restore"))
    assert restored == f"已恢复事实 {rows['old']}：用 Arch Linux"

    facts = await _facts(BOB)
    assert set(facts) == {"在找客户端逆向岗", "养了一只猫 叫年糕", "用 Arch Linux"}
    assert all(f.locked and f.archived_at is None for f in facts.values())  # the pipelines keep what he asked for
    assert facts["在找客户端逆向岗"].importance == 3  # a rewrite keeps the rating
    assert (facts["养了一只猫 叫年糕"].importance, facts["养了一只猫 叫年糕"].weight) == (4, 4.0)

    assert "已归档事实" in await _said(memory.set_fact_status(bob, rows["old"], "archive"))
    assert (await _facts(BOB))["用 Arch Linux"].archive_reason == "manual"
    async with get_session() as s:
        audited = await s.scalars(select(ConfigAudit.action).where(ConfigAudit.actor == f"qq:{BOB}"))
        assert sorted(audited) == ["archive", "create", "edit", "restore", "rewrite"]


async def test_a_member_cannot_touch_someone_elses_profile(rows: dict[str, int]) -> None:
    alice = _as(ALICE)
    assert "在找数据爬虫岗" in await _said(memory.list_facts(alice, user_id=BOB))  # reading is as get_profile
    refused = [
        await _said(memory.list_facts(alice, user_id=BOB, archived=True)),
        await _said(memory.save_fact(alice, "其实是卧底", user_id=BOB)),
        await _said(memory.save_fact(alice, "其实是卧底", fact_id=rows["job"])),
        await _said(memory.set_fact_status(alice, rows["job"], "archive")),
        await _said(memory.set_fact_status(alice, rows["old"], "restore")),
        await _said(memory.edit_profile(alice, summary="其实是卧底", user_id=BOB)),
        await _said(memory.clear_profile(alice, user_id=BOB)),
        await _said(memory.set_recording(alice, False, user_id=BOB)),
    ]
    assert all(r.startswith(DENIED) for r in refused), refused
    active = {text: f.archived_at is None for text, f in (await _facts(BOB)).items()}
    assert active == {"在找数据爬虫岗": True, "用 Arch Linux": False}
    async with get_session() as s:
        profile = await s.get(UserProfile, (GROUP, BOB))
        assert profile is not None
        assert (profile.summary, profile.opted_out) == ("在找数据爬虫岗", False)

    # A superuser may.
    assert "已归档事实" in await _said(memory.set_fact_status(_as(ROOT), rows["job"], "archive"))
    assert "已记下事实" in await _said(memory.save_fact(_as(ROOT), "是群里的元老", user_id=BOB))


async def test_topics_and_the_glossary_take_a_superuser(rows: dict[str, int]) -> None:
    alice, root = _as(ALICE), _as(ROOT)
    lunch, rust = rows["lunch"], rows["rust"]
    refused = [
        await _said(memory.edit_topic(alice, lunch, title="改掉")),
        await _said(memory.set_topic_status(alice, lunch, "close")),
        await _said(memory.set_topic_status(alice, lunch, "archive")),
        await _said(memory.list_topics(alice, status="archived")),
        await _said(memory.save_term(alice, "年糕", "Bob 的猫")),
        await _said(memory.delete_term(alice, "年糕")),
    ]
    assert all(r.startswith(DENIED) for r in refused), refused
    assert {t.title for t in await open_topics(GROUP)} == {"午饭", "Rust 报错"}
    assert f"{lunch}｜进行中｜" in await _said(memory.list_topics(alice))  # anyone may look

    assert await _said(memory.set_topic_status(root, lunch, "close")) == f"已结束话题 {lunch}「午饭」"
    assert await _said(memory.set_topic_status(root, rust, "archive")) == f"已归档话题 {rust}「Rust 报错」"
    assert await open_topics(GROUP) == []  # neither is in the requests' context any more
    listed = await _said(memory.list_topics(root))
    assert "午饭" in listed
    assert "Rust 报错" not in listed  # an archived topic is out of the agent's sight
    archived = await _said(memory.list_topics(root, status="archived"))
    assert "Rust 报错" in archived
    assert "的摘要" not in archived  # only its title
    assert "已恢复话题" in await _said(memory.set_topic_status(root, rust, "restore"))
    assert "这个话题已经结束了" in await _said(memory.set_topic_status(root, lunch, "close"))

    edited = await _said(memory.edit_topic(root, lunch, title="食堂", summary="食堂：涨价了", importance=5))
    assert edited.startswith("已改")
    assert (await _said(memory.edit_topic(root, lunch, importance=6))).startswith("[工具错误] 重要度")
    async with get_session() as s:
        topic = await s.get(Topic, lunch)
        assert topic is not None
        assert (topic.title, topic.summary, topic.importance) == ("食堂", "涨价了", 5)
        assert topic.weight == topic_weight(5, 10, 2)
        assert topic.scored_at is not None  # curation leaves it alone

    # A topic of another group is not this group's to change.
    assert "本群没有编号" in await _said(memory.set_topic_status(root, rows["elsewhere"], "archive"))
    assert "本群没有编号" in await _said(memory.edit_topic(root, rows["elsewhere"], title="改掉"))

    assert await _said(memory.save_term(root, "年糕", "Bob 的猫", ["糕糕"])) == "已加入词典：年糕：Bob 的猫"
    assert await _said(memory.save_term(root, "年糕", "Bob 养的橘猫")) == "已改写词条：年糕：Bob 养的橘猫"
    async with get_session() as s:
        [term] = (await s.scalars(select(GlossaryTerm).where(GlossaryTerm.group_id == GROUP))).all()
        assert (term.definition, term.aliases, term.locked) == ("Bob 养的橘猫", [], True)
    assert await _said(memory.delete_term(root, "年糕")) == "已删除词条「年糕」"
    assert "词典里没有" in await _said(memory.delete_term(root, "年糕"))


async def test_a_profile_can_be_cleared_and_recording_stopped_by_its_owner(rows: dict[str, int]) -> None:
    bob = _as(BOB)
    assert await _said(memory.set_recording(bob, False)) == "已停止记录"
    assert "选择了不被记录" in await _said(memory.save_fact(bob, "养了一只猫"))
    hidden = await _said(memory.list_facts(_as(ALICE), user_id=BOB))
    assert hidden == "没有这个人的画像（可能选择了不被记录）"
    assert "（已停止记录）" in await _said(memory.list_facts(bob))
    assert await _said(memory.set_recording(bob, True)) == "已恢复记录"

    assert await _said(memory.clear_profile(bob)) == "已清空画像（2 条事实）"
    assert await _facts(BOB) == {}
    async with get_session() as s:
        emptied = await s.get(UserProfile, (GROUP, BOB))
        assert emptied is not None
        assert (emptied.summary, emptied.interests, emptied.traits) == ("", [], [])
        assert emptied.since is not None  # what he said before stays out of the profile later chat builds
        topic = await s.get(Topic, rows["lunch"])
        assert topic is not None
        assert topic.participants == [ALICE]
    assert "没有可清空的画像" in await _said(memory.clear_profile(bob))


async def test_a_full_profile_takes_no_more_facts(rows: dict[str, int]) -> None:
    capped = _as(BOB, Settings.model_validate({"memory": {"facts_per_user": 1}}))
    assert "到上限了" in await _said(memory.save_fact(capped, "养了一只猫"))
    assert "已改写事实" in await _said(memory.save_fact(capped, "在找逆向岗", fact_id=rows["job"]))
    assert (await _said(memory.save_fact(_as(BOB), "字" * 201))).startswith("[工具错误] 一条事实最多 200 字")
