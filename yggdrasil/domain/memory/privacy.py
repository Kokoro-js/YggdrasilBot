"""Privacy commands: 不要记我 / 记得我 (opt-out) and 忘记我 (forget). Raw messages are always kept.

A profile row is never deleted. It holds the member's opt-out, and ``since``: only what they said after it feeds the
profile. Deleting the row lost both: an opted-out member was profiled again, and a forgotten profile was rebuilt from
the member's whole history at the next run.
"""

from sqlalchemy import case, delete, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from yggdrasil.core.db.models import Topic, UserProfile, UserProfileFact
from yggdrasil.core.db.session import get_session

# A profile with something to show; one emptied by ``forget_user`` has none of it.
HAS_CONTENT = or_(
    UserProfile.summary != "", func.cardinality(UserProfile.interests) > 0, func.cardinality(UserProfile.traits) > 0
)


async def set_opt_out(group_id: int, user_id: int, opted_out: bool) -> None:
    """Stop (or resume) profile extraction for the user; an opted-out profile is hidden from search. Resuming starts
    from now: what they said while opted out stays out of the profile."""
    stmt = pg_insert(UserProfile).values(group_id=group_id, user_id=user_id, opted_out=opted_out)
    changed = {"opted_out": opted_out, "updated_at": func.now()}
    if not opted_out:
        changed["since"] = case((UserProfile.opted_out, func.now()), else_=UserProfile.since)
    async with get_session() as session:
        await session.execute(stmt.on_conflict_do_update(index_elements=["group_id", "user_id"], set_=changed))


async def forget_user(group_id: int, user_id: int) -> dict[str, int]:
    """Forget what is known of the user in the group: their facts are deleted, the profile is emptied and they are
    dropped from topic participants. What they said before now stays out of the profile later chat builds, and an
    opt-out stays in force. Returns how much there was to forget."""
    emptied = {
        "display_name": "",
        "summary": "",
        "interests": [],
        "traits": [],
        "since": func.now(),
        "updated_at": func.now(),
    }
    mine = (UserProfile.group_id == group_id, UserProfile.user_id == user_id)
    async with get_session() as session:
        facts = await session.execute(
            delete(UserProfileFact).where(UserProfileFact.group_id == group_id, UserProfileFact.user_id == user_id)
        )
        profiles = await session.scalar(select(func.count()).select_from(UserProfile).where(*mine, HAS_CONTENT)) or 0
        stmt = pg_insert(UserProfile).values(group_id=group_id, user_id=user_id, **emptied)
        await session.execute(stmt.on_conflict_do_update(index_elements=["group_id", "user_id"], set_=emptied))
        topics = await session.execute(
            update(Topic)
            .where(Topic.group_id == group_id, Topic.participants.contains([user_id]))
            .values(participants=func.array_remove(Topic.participants, user_id))
        )
    return {
        "profiles": profiles,
        "facts": facts.rowcount or 0,  # pyright: ignore[reportAttributeAccessIssue]
        "topics": topics.rowcount or 0,  # pyright: ignore[reportAttributeAccessIssue]
    }
