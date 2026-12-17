"""``bot_status``: what the bot process knows about itself right now (version, pod, uptime, the QQ connection, the
models in use, the group's last 24 hours, the database and Redis). Read-only and without secrets, so any group member
may ask; it comes with the ``qq`` skill. The worker and the scheduler run in other pods and are not seen from here."""

import asyncio
import socket
import time
from datetime import UTC, datetime, timedelta

from pydantic_ai import RunContext
from redis.exceptions import RedisError
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError

from yggdrasil import __version__
from yggdrasil.agent.deps import Deps
from yggdrasil.agent.tools.base import chat_tool
from yggdrasil.db.models import Invocation, Message
from yggdrasil.db.session import get_session
from yggdrasil.kv import redis_client
from yggdrasil.qq import state
from yggdrasil.qq.client import QQ
from yggdrasil.qq.model import QQError
from yggdrasil.runtime import snapshot
from yggdrasil.tools.errors import ToolError

_PROTOCOLS = {"milky": "Milky", "onebot": "OneBot"}
_TASKS = {"chat": "答疑", "tldr": "总结", "vision": "识图"}
_UNITS = (("天", 86400), ("小时", 3600), ("分", 60), ("秒", 1))


def _span(seconds: float) -> str:
    """A duration in its two largest units: ``3 天 4 小时``, ``5 分 2 秒``, ``7 秒``."""
    left = max(int(seconds), 0)
    parts: list[str] = []
    for unit, size in _UNITS:
        n, left = divmod(left, size)
        if n or (size == 1 and not parts):
            parts.append(f"{n} {unit}")
    return " ".join(parts[:2])


def _ms(started: float) -> str:
    return f"{(time.perf_counter() - started) * 1000:.0f} ms"


async def _qq(qq: QQ) -> list[str]:
    key, now = str(qq.self_id), time.time()
    if key not in state.connected:
        line = "未连接"
    elif key in state.offline:
        line = "连接着，但 QQ 报告这个账号已下线"
    else:
        line = "在线"
    if since := state.connected.get(key):
        line += f"，已连接 {_span(now - since)}"
    if seen := state.last_heartbeat.get(key):
        line += f"，最近一次收到事件在 {_span(now - seen)}前"
    try:
        endpoint = await qq.endpoint()
    except QQError as e:
        side = f"没问到（{e}）"
    else:
        side = f"{endpoint.name} {endpoint.version}".strip()
        if endpoint.qq_version:
            side += f"，登录的 QQ 客户端是 {endpoint.qq_version}"
    return [f"QQ：{_PROTOCOLS[qq.protocol]} 协议，{line}", f"QQ 端：{side}"]


def _models() -> str:
    routes = snapshot().routes
    shown = [
        f"{label} {routes[task].model}" + (f"（备用 {fallback}）" if (fallback := routes[task].fallback_model) else "")
        for task, label in _TASKS.items()
        if task in routes
    ]
    return "模型：" + ("，".join(shown) or "没有配置")


async def _database(group_id: int) -> list[str]:
    since = datetime.now(UTC) - timedelta(hours=24)
    started = time.perf_counter()
    try:
        async with get_session() as s:
            await s.execute(select(1))
            took = _ms(started)
            messages = await s.scalar(
                select(func.count()).select_from(Message).where(Message.group_id == group_id, Message.sent_at >= since)
            )
            rows = (
                await s.execute(
                    select(Invocation.status, func.count())
                    .where(Invocation.group_id == group_id, Invocation.created_at >= since)
                    .group_by(Invocation.status)
                )
            ).tuples()
    except (SQLAlchemyError, OSError) as e:
        return [f"数据库：出错（{type(e).__name__}）"]
    runs = dict(rows.all())
    usage = f"消息 {messages or 0} 条，调用 {sum(runs.values())} 次，其中失败 {runs.get('failed', 0)} 次"
    return [f"本群近 24 小时：{usage}", f"数据库：正常（{took}）"]


async def _redis() -> list[str]:
    started = time.perf_counter()
    try:
        await redis_client().ping()
    except (RedisError, OSError) as e:
        return [f"Redis：出错（{type(e).__name__}）"]
    return [f"Redis：正常（{_ms(started)}）"]


@chat_tool("bot_status")
async def bot_status(ctx: RunContext[Deps]) -> str:
    """查你自己现在的运行状态：版本、所在 pod、运行了多久，QQ 连接（协议、是否在线、QQ 端的名字和版本），用的模型，
    本群近 24 小时的消息数和调用次数，数据库和 Redis 是否正常。"""
    if ctx.deps.group_id is None:
        raise ToolError("只能在群聊里用")
    qq, database, redis = await asyncio.gather(_qq(ctx.deps.qq), _database(ctx.deps.group_id), _redis())
    uptime = _span(time.time() - state.started)
    return "\n".join(
        [f"版本：{__version__}（pod {socket.gethostname()}，已运行 {uptime}）", *qq, _models(), *database, *redis]
    )
