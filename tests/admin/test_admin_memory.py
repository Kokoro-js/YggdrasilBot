"""Memory console: fact scores and archive state, restoring an archived fact (which curation then keeps); ending
and archiving topics that are still open."""

from datetime import UTC, datetime, timedelta

import httpx
import pytest
from sqlalchemy import select

from tests.memory.helpers import mv
from tests.support.db import topic
from tests.support.groups import fresh_group
from yggdrasil.core.db.models import Topic, UserAlias, UserProfile, UserProfileFact
from yggdrasil.core.db.session import get_session
from yggdrasil.domain.memory import topics
from yggdrasil.domain.memory.search import open_topics

pytestmark = pytest.mark.db

GROUP, USER = fresh_group(), 20003
TOPIC_GROUP, OTHER_GROUP = fresh_group(), fresh_group()


@pytest.fixture
async def facts() -> dict[str, int]:
    now = datetime.now(UTC)
    rows = {
        "engineer": UserProfileFact(fact="是后端工程师", importance=5, weight=5.0, scored_at=now),
        "arch": UserProfileFact(
            fact="用 Arch Linux", importance=3, weight=3.0, scored_at=now, archived_at=now, archive_reason="cap"
        ),
    }
    async with get_session() as s:
        s.add(UserProfile(group_id=GROUP, user_id=USER, display_name="老王"))
        for f in rows.values():
            f.group_id, f.user_id, f.source_msg_ids = GROUP, USER, [1]
        s.add_all(rows.values())
        await s.flush()
        return {k: f.id for k, f in rows.items()}


async def test_restored_fact_comes_back_locked(client: httpx.AsyncClient, facts: dict[str, int]) -> None:
    base = f"/api/memory/profiles/{GROUP}/{USER}"
    shown = (await client.get(base)).json()["facts"]
    # Active facts first; scores and archive state are shown.
    assert [(f["fact"], f["importance"], f["weight"], f["archive_reason"], f["locked"]) for f in shown] == [
        ("是后端工程师", 5, 5.0, None, False),
        ("用 Arch Linux", 3, 3.0, "cap", False),
    ]

    r = await client.post(f"{base}/facts/{facts['arch']}/restore")
    assert r.status_code == 200
    assert (r.json()["archived_at"], r.json()["archive_reason"], r.json()["locked"]) == (None, None, True)
    assert (await client.post(f"{base}/facts/{facts['engineer']}/restore")).status_code == 409
    assert (await client.post(f"/api/memory/profiles/{GROUP}/1/facts/{facts['arch']}/restore")).status_code == 404


@pytest.fixture
async def open_ids() -> dict[str, int]:
    """Three open topics in one group, one in another."""
    rows = {
        name: topic(
            OTHER_GROUP if name == "elsewhere" else TOPIC_GROUP, name, participants=[USER] if name == "a" else []
        )
        for name in ("a", "b", "c", "elsewhere")
    }
    async with get_session() as s:
        s.add_all(rows.values())
        await s.flush()
        return {name: t.id for name, t in rows.items()}


async def _topic(topic_id: int) -> Topic:
    async with get_session() as s:
        return await s.get_one(Topic, topic_id)


async def test_an_open_topic_can_be_ended_or_archived_by_hand(
    client: httpx.AsyncClient, open_ids: dict[str, int]
) -> None:
    mine = await client.get("/api/memory/topics", params={"group_id": TOPIC_GROUP, "user_id": USER})
    assert [t["title"] for t in mine.json()["items"]] == ["a"]  # the filter by participant
    r = await client.post(f"/api/memory/topics/{open_ids['a']}/close")
    assert (r.status_code, r.json()["status"]) == (200, "closed")
    assert (await client.post(f"/api/memory/topics/{open_ids['a']}/close")).status_code == 409  # already ended
    r = await client.post(f"/api/memory/topics/{open_ids['b']}/archive", json={"archived": True})
    assert (r.status_code, r.json()["status"]) == (200, "archived")
    assert [t.title for t in await open_topics(TOPIC_GROUP)] == ["c"]  # what requests still list as ongoing
    for name in ("a", "b"):
        assert (await _topic(open_ids[name])).closed_at is not None  # profiles read topics in the order they ended

    # Segmenting that began before the topic was ended adds its messages and does not open the topic again.
    late = mv(0, "还在聊")
    async with get_session() as s:
        op = topics.ContinueTopic(topic_id=open_ids["a"], message_ids=[late.id])
        await topics._apply(s, TOPIC_GROUP, [op], {late.id: late})  # pyright: ignore[reportPrivateUsage]
    continued = await _topic(open_ids["a"])
    assert (continued.status, continued.msg_count) == ("closed", 1)


@pytest.mark.usefixtures("open_ids")
async def test_ending_all_open_topics_leaves_other_groups_alone(client: httpx.AsyncClient) -> None:
    r = await client.post("/api/memory/topics/close-open", json={"group_id": TOPIC_GROUP})
    assert r.json() == {"closed": 3}
    assert await open_topics(TOPIC_GROUP) == []
    assert [t.title for t in await open_topics(OTHER_GROUP)] == ["elsewhere"]
    async with get_session() as s:
        ended = (await s.scalars(select(Topic.closed_at).where(Topic.group_id == TOPIC_GROUP))).all()
    assert all(ended)


@pytest.fixture
async def aliases() -> None:
    """USER's names: the profile's and an older one in GROUP, another in TOPIC_GROUP."""
    now = datetime.now(UTC)
    async with get_session() as s:
        s.add_all(
            [
                UserAlias(group_id=GROUP, user_id=USER, name="老王", last_seen=now),
                UserAlias(group_id=GROUP, user_id=USER, name="小王", last_seen=now - timedelta(days=30)),
                UserAlias(group_id=TOPIC_GROUP, user_id=USER, name="阿强", last_seen=now),
            ]
        )


@pytest.mark.usefixtures("open_ids", "aliases")
async def test_topics_name_their_participants_and_offer_them_per_group(client: httpx.AsyncClient) -> None:
    listed = (await client.get("/api/memory/topics", params={"group_id": TOPIC_GROUP})).json()["items"]
    # The card of the topic's own group, not the one he goes by elsewhere.
    assert {t["title"]: t["participant_names"] for t in listed} == {"a": ["阿强"], "b": [], "c": []}
    mine = await client.get("/api/memory/topics/participants", params={"group_id": TOPIC_GROUP})
    assert [p["user_id"] for p in mine.json()] == [USER]
    assert set(mine.json()[0]["names"]) == {"阿强", "老王", "小王"}  # the filter searches every name he has had
    assert (await client.get("/api/memory/topics/participants", params={"group_id": OTHER_GROUP})).json() == []
    assert (await client.get("/api/memory/topics/participants")).json() == mine.json()


@pytest.mark.usefixtures("facts", "aliases")
async def test_a_profile_shows_former_names_and_is_found_by_one(client: httpx.AsyncClient) -> None:
    async with get_session() as s:
        profile = await s.get(UserProfile, (GROUP, USER))
        assert profile is not None
        profile.summary = "写后端"  # a profile with nothing in it is not listed
    found = (await client.get("/api/memory/profiles", params={"group_id": GROUP, "q": "小王"})).json()["items"]
    assert [(p["display_name"], p["former_names"]) for p in found] == [("老王", ["小王"])]
    assert (await client.get(f"/api/memory/profiles/{GROUP}/{USER}")).json()["former_names"] == ["小王"]
