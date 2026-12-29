"""Defaults written on first start. Everything here is editable from the dashboard afterwards."""

from sqlalchemy import func, select

from yggdrasil.core.db.models import CommandTrigger, SettingsDoc
from yggdrasil.core.db.session import get_session
from yggdrasil.core.log import LOGGER
from yggdrasil.domain.triggers.commands import COMMANDS


async def seed_defaults() -> None:
    async with get_session() as session:
        if not await session.scalar(select(func.count()).select_from(CommandTrigger)):
            rules = [CommandTrigger(handler=name, **rule) for name, c in COMMANDS.items() for rule in c.rules]
            session.add_all(rules)
            LOGGER.info("seeded {} default command triggers", len(rules))
        if await session.get(SettingsDoc, "global") is None:
            session.add(SettingsDoc(key="global", value={}))
