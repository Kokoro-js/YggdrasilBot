"""Bot process: ``python -m yggdrasil``."""

import asyncio
import contextlib
import logging
import time

import nonebot
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from nonebot.adapters.onebot.v11 import Adapter as OneBotV11Adapter
from sqlalchemy import text

from yggdrasil.config import APP_CONFIG, DB_CONFIG, LOG_CONFIG
from yggdrasil.core.log import LOGGER, setup_logging
from yggdrasil.qq.milky import Adapter as MilkyAdapter

_tasks: list[asyncio.Task] = []
_gauges: dict[str, list[tuple[float, dict[str, str]]]] = {}


async def _gauge_loop() -> None:
    """Refresh DB-derived gauges (memory lag, partitions runway, pending reviews) and sandbox workspace
    gauges once a minute; also drops sandbox mappings whose claim is gone."""
    from yggdrasil.db.partitions import months_of_runway
    from yggdrasil.db.session import engine
    from yggdrasil.moderation.review import refresh_pending
    from yggdrasil.runtime import snapshot
    from yggdrasil.schedule import pending_count as schedule_pending_count

    while True:
        try:
            pending = await refresh_pending()
            _gauges["review"] = [(pending, {})]
            _gauges["schedule_pending"] = [(float(await schedule_pending_count()), {})]
            async with engine().connect() as conn:
                _gauges["runway"] = [(await months_of_runway(conn), {})]
                lag = []
                for gid, group in snapshot().groups.items():
                    if not group.enabled:
                        continue
                    for pipeline in ("chunk", "topic"):
                        row = await conn.execute(
                            text(
                                "SELECT count(*) FROM messages WHERE group_id = :g AND NOT recalled AND id > "
                                "COALESCE((SELECT last_msg_id FROM pipeline_state WHERE pipeline = :p "
                                "AND group_id = :g), 0)"
                            ),
                            {"g": gid, "p": pipeline},
                        )
                        lag.append((float(row.scalar() or 0), {"group": str(gid), "pipeline": pipeline}))
                _gauges["lag"] = lag
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.exception("gauge refresh failed")
        await _sandbox_gauges()
        await asyncio.sleep(60)


async def _sandbox_gauges() -> None:
    from yggdrasil.sandbox import manager

    mgr = manager()
    if not mgr.configured:
        return
    try:
        await mgr.reconcile()
        infos = [i for i in await mgr.list() if not i.pending]
        _gauges["sandbox_workspaces"] = [(float(len(infos)), {})]
        _gauges["sandbox_links"] = [(float(sum(len(i.links) for i in infos)), {})]
    except asyncio.CancelledError:
        raise
    except Exception:
        LOGGER.exception("sandbox gauge refresh failed")


def _protocols(self_ids: set[str]) -> dict[str, str]:
    """The protocol ("milky" | "onebot") of each connected bot in ``self_ids``."""
    from yggdrasil.qq.client import client

    out: dict[str, str] = {}
    for sid, bot in nonebot.get_bots().items():
        if sid in self_ids:
            with contextlib.suppress(TypeError):
                out[sid] = client(bot).protocol
    return out


def _per_protocol(self_ids: set[str]) -> list[tuple[float, dict[str, str]]]:
    counts = {"milky": 0, "onebot": 0}
    for protocol in _protocols(self_ids).values():
        counts[protocol] += 1
    return [(float(n), {"protocol": p}) for p, n in counts.items()]


def _register_gauges() -> None:
    from yggdrasil.core.metrics import observe_gauge
    from yggdrasil.ingest.writer import WRITER
    from yggdrasil.qq import state

    observe_gauge("ygg.qq.connected", "{bot}", lambda: _per_protocol(set(state.connected)))
    # Connected and not reported logged out: what actually decides whether QQ messages flow.
    observe_gauge("ygg.qq.logged_in", "{bot}", lambda: _per_protocol(set(state.connected) - state.offline))

    def heartbeat_age() -> list[tuple[float, dict[str, str]]]:
        # OneBot only: Milky has no heartbeat, its last event says nothing about a quiet group's connection.
        onebot = [sid for sid, p in _protocols(set(state.connected)).items() if p == "onebot"]
        now = time.time()
        return [(now - state.last_heartbeat[s], {"self_id": s}) for s in onebot if s in state.last_heartbeat]

    observe_gauge("ygg.qq.heartbeat_age", "s", heartbeat_age)
    # A few between flushes; one that keeps growing means the database is refusing what the groups say.
    observe_gauge("ygg.ingest.queue", "{message}", lambda: [(float(WRITER.pending), {})])
    observe_gauge("ygg.review.pending", "{review}", lambda: _gauges.get("review", []))
    observe_gauge("ygg.partitions.runway", "mo", lambda: _gauges.get("runway", []))
    observe_gauge("ygg.memory.lag", "{message}", lambda: _gauges.get("lag", []))
    observe_gauge("ygg.sandbox.workspaces", "{workspace}", lambda: _gauges.get("sandbox_workspaces", []))
    observe_gauge("ygg.sandbox.links", "{link}", lambda: _gauges.get("sandbox_links", []))
    observe_gauge("ygg.schedule.pending", "{task}", lambda: _gauges.get("schedule_pending", []))


def _health_routes(app: FastAPI) -> None:
    from yggdrasil.db.session import engine

    @app.get("/healthz", include_in_schema=False)
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz", include_in_schema=False)
    async def readyz() -> JSONResponse:
        try:
            async with engine().connect() as conn:
                await conn.execute(text("SELECT 1"))
        except Exception as e:
            return JSONResponse({"status": "db unavailable", "error": str(e)[:200]}, status_code=503)
        return JSONResponse({"status": "ok", "bots": list(nonebot.get_bots())})

    @app.get("/drainz", include_in_schema=False)
    async def drainz(max_wait: float = 170) -> dict[str, int]:
        """preStop hook: hold the pod (and its QQ connections) until in-flight replies are sent.

        The terminating pod is already out of the Service, so the dashboard is served by the new pod. The QQ
        connections move at shutdown: SnowLuma reconnects to the new pod once SIGTERM closes its socket, and the new
        pod's Milky link connects once this one releases the link lease (``qq.milky_link``).
        """
        from yggdrasil.core.inflight import drain

        left = await drain(min(max_wait, 600))
        LOGGER.info("drained for shutdown; {} tasks still running", left)
        return {"left": left}


def main() -> None:
    nonebot.init(
        # FastAPI serves OneBot's reverse WebSocket and the dashboard; Milky needs an HTTP and a WebSocket client.
        driver="~fastapi+~httpx+~websockets",
        host=APP_CONFIG.host,
        port=APP_CONFIG.port,
        onebot_access_token=APP_CONFIG.onebot_access_token or None,
        command_start={""},
        command_sep={" "},
        nickname=set(),
        log_level=LOG_CONFIG.level,
        superusers={str(u) for u in APP_CONFIG.bootstrap_superusers},
        fastapi_reload=False,
        # FastAPI >= 0.142 adds its own OTLP exporters from OTEL_EXPORTER_OTLP_ENDPOINT at lifespan
        # startup, on top of setup_telemetry's: every span and metric was exported twice.
        fastapi_extra={"telemetry": {"auto_configure": False}},
        # Don't let NoneBot read .env (it logs every key, incl. secrets, at DEBUG). A falsy value
        # makes it fall back to (".env", ".env.<env>"), so point it at a file that never exists.
        _env_file=("__nonebot_env_disabled__",),
    )
    setup_logging()
    # NoneBot's uvicorn log config already routes uvicorn.* to loguru; stop a second copy via root.
    logging.getLogger("uvicorn").propagate = False
    driver = nonebot.get_driver()
    # Milky has no static clients: qq.milky_link connects it as configured in the console.
    driver.register_adapter(OneBotV11Adapter)
    driver.register_adapter(MilkyAdapter)
    app: FastAPI = nonebot.get_app()

    from yggdrasil.core.telemetry import setup_telemetry, shutdown_telemetry
    from yggdrasil.qq import hooks, milky_link

    setup_telemetry("yggdrasil-bot", app)
    hooks.install()
    milky_link.install()
    _register_gauges()
    _health_routes(app)
    try:
        from yggdrasil.admin import mount
    except ImportError:
        LOGGER.warning("admin dashboard module not available")
    else:
        mount(app)

    nonebot.load_plugin("yggdrasil.bot.plugin")

    @driver.on_startup
    async def _startup() -> None:
        from pydantic_ai import Agent
        from pydantic_ai.models.instrumented import InstrumentationSettings

        from yggdrasil import runtime
        from yggdrasil.agent.bridge import register_bridge
        from yggdrasil.db.session import init_engine
        from yggdrasil.execution import tokens
        from yggdrasil.execution.record import fail_stale_running
        from yggdrasil.gallery import collect as gallery_collect
        from yggdrasil.ingest.writer import WRITER
        from yggdrasil.moderation.review import expire_loop
        from yggdrasil.pipeline.followup import run_followup
        from yggdrasil.pipeline.report import run_report
        from yggdrasil.readiness import wait_for_dependencies
        from yggdrasil.relay.server import start_relay
        from yggdrasil.sandbox import manager
        from yggdrasil.sandbox.jobs import runner
        from yggdrasil.schedule import recover_stale as recover_stale_schedules
        from yggdrasil.schedule.runner import configure as configure_schedule
        from yggdrasil.schedule.runner import run_forever as schedule_forever
        from yggdrasil.seed import seed_defaults
        from yggdrasil.stickers import collect as sticker_collect
        from yggdrasil.stickers.drop import deliver_forever

        init_engine(statement_timeout_ms=DB_CONFIG.bot_statement_timeout_ms)
        await wait_for_dependencies()
        await seed_defaults()
        if stale := await fail_stale_running():
            LOGGER.warning("marked {} orphaned running invocation(s) as failed", stale)
        if stale_sched := await recover_stale_schedules():
            LOGGER.warning("marked {} orphaned running scheduled task(s) as failed", stale_sched)
        snap = await runtime.load()
        WRITER.register_hook(sticker_collect.ingest_hook)
        WRITER.register_hook(gallery_collect.ingest_hook)
        register_bridge()
        runner().configure(report=run_report, bill=tokens.add)
        configure_schedule(followup=run_followup)
        Agent.instrument_all(
            InstrumentationSettings(
                include_content=snap.settings().privacy.capture_llm_content, include_binary_content=False
            )
        )
        _tasks.extend(
            asyncio.create_task(coro, name=name)
            for name, coro in (
                ("config-listener", runtime.listen_forever()),
                ("ingest-writer", WRITER.run()),
                ("review-expiry", expire_loop()),
                ("gauges", _gauge_loop()),
                ("sticker-drop", deliver_forever()),
                ("scheduler", schedule_forever()),
                ("chat-pictures", gallery_collect.FETCHER.run()),
            )
        )
        if manager().configured:
            # Background jobs: resumes whatever was running before this process started.
            _tasks.append(asyncio.create_task(runner().run_forever(), name="sandbox-jobs"))
        await start_relay()  # after runtime.load: it routes by the snapshot's agent route
        LOGGER.info("yggdrasil bot started on {}:{}", APP_CONFIG.host, APP_CONFIG.port)

    @driver.on_shutdown
    async def _shutdown() -> None:
        from yggdrasil.db.session import dispose_engine
        from yggdrasil.ingest.writer import WRITER
        from yggdrasil.relay.server import stop_relay
        from yggdrasil.sandbox.jobs import runner
        from yggdrasil.tools.net import close_shared_clients

        await stop_relay()
        for task in _tasks:
            task.cancel()
        for task in _tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        await runner().aclose()  # in-flight job visits; the jobs keep running and are resumed on restart
        await close_shared_clients()
        try:
            await WRITER.flush()
        except Exception:
            LOGGER.exception("shutdown: {} messages were not stored", WRITER.pending)
        await dispose_engine()
        shutdown_telemetry()

    nonebot.run()


if __name__ == "__main__":
    main()
