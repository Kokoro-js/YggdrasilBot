"""Private notifications sent to superusers."""

from yggdrasil.core.log import LOGGER
from yggdrasil.core.runtime import snapshot
from yggdrasil.domain.delivery import private
from yggdrasil.qq import segments as seg
from yggdrasil.qq.client import QQ


async def notify_admins(qq: QQ, text: str) -> None:
    for uid in snapshot().superusers:
        try:
            message_id = await qq.send(group_id=None, user_id=uid, segments=[seg.text(text)])
        except Exception as e:
            LOGGER.warning("notify admin {} failed: {}", uid, e)
            continue
        await private.keep(uid, text, is_self=True, message_id=message_id)
