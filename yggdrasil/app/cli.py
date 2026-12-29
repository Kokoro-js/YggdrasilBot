"""Bootstrap / ops CLI: ``python -m yggdrasil.app.cli <command>``.

Everything here can also be done from the dashboard; the CLI exists for first setup
and scripted environments. API keys are read from an environment variable, never argv.
"""

import argparse
import asyncio
import json
import os
import sys
from datetime import UTC, datetime

from pydantic import ValidationError
from sqlalchemy import select

from yggdrasil.core.audit import DomainError, audited_write
from yggdrasil.core.crypto import encrypt, mask
from yggdrasil.core.db.models import Group, Provider
from yggdrasil.core.db.session import dispose_engine, get_session
from yggdrasil.domain.gallery import collect as gallery_collect
from yggdrasil.domain.stores import admins as admins_store
from yggdrasil.domain.stores import groups as groups_store
from yggdrasil.domain.stores import providers as providers_store
from yggdrasil.domain.stores import routes as routes_store
from yggdrasil.llm.catalog import load_catalog
from yggdrasil.llm.tasks import TASKS


def _out(*parts: object) -> None:
    sys.stdout.write(" ".join(str(p) for p in parts) + "\n")


async def provider_add(args: argparse.Namespace) -> None:
    key = os.environ.get(args.key_env) if args.key_env else None
    if args.key_env and not key:
        raise SystemExit(f"env var {args.key_env} is empty")
    async with audited_write("cli", "provider", "upsert", reload=True) as c:
        p = await c.session.scalar(select(Provider).where(Provider.name == args.name))
        if p is None:
            p = Provider(name=args.name, base_url=args.base_url)
            c.session.add(p)
        elif p.api_key_enc and not key and providers_store.other_host(p.base_url, args.base_url):
            raise SystemExit("the stored key does not follow to another host: pass --key-env")
        p.base_url = args.base_url.rstrip("/")
        p.api_format = args.format
        if key:
            p.api_key_enc = encrypt(key)
        await c.session.flush()
        c.entity_id = str(p.id)
        c.detail = {"name": p.name, "base_url": p.base_url, "format": p.api_format}
        _out("provider", p.id, p.name, p.base_url, "key", mask(key) if key else "(unchanged)")


async def provider_refresh(args: argparse.Namespace) -> None:
    async with get_session() as session:
        p = await session.scalar(select(Provider).where(Provider.name == args.name))
        if p is None:
            raise SystemExit(f"no provider {args.name}")
        probe, ids, upstream = await providers_store.fetch_models(p)
        if not probe.ok:
            raise SystemExit(f"GET {p.base_url}/models failed ({probe.status_code}): {probe.error}")
        pid = p.id
    catalog = await load_catalog()
    async with audited_write("cli", "provider", "refresh_models", pid, reload=True) as c:
        p = await c.session.get(Provider, pid)
        if p is None:
            raise SystemExit(f"no provider {args.name}")
        p.models = ids
        p.upstream_caps = upstream
        p.models_fetched_at = datetime.now(UTC)
        providers_store.apply_caps(p, catalog, await providers_store.load_twins(c.session))
        c.detail = {"count": len(ids), "with_caps": len(p.model_caps), "upstream_caps": len(upstream)}
        _out(p.name, json.dumps(p.models, ensure_ascii=False), f"caps={len(p.model_caps)}")


async def provider_list(_: argparse.Namespace) -> None:
    async with get_session() as session:
        for p in (await session.scalars(select(Provider).order_by(Provider.id))).all():
            _out(p.id, p.name, p.base_url, "enabled" if p.enabled else "disabled", len(p.models or []), "models")


async def route_set(args: argparse.Namespace) -> None:
    if args.task not in TASKS:
        raise SystemExit(f"unknown task {args.task}; one of {', '.join(TASKS)}")
    params = {}
    for kv in args.param or []:
        k, _, v = kv.partition("=")
        try:
            params[k] = json.loads(v)
        except ValueError:
            params[k] = v
    async with get_session() as session:
        p = await session.scalar(select(Provider).where(Provider.name == args.provider))
        if p is None:
            raise SystemExit(f"no provider {args.provider}")
        fallback_pid: int | None = None
        fallback_model: str | None = None
        if args.fallback:
            fp_name, _, fmodel = args.fallback.partition(":")
            fp = await session.scalar(select(Provider).where(Provider.name == fp_name))
            if fp is None or not fmodel:
                raise SystemExit("--fallback must be provider:model")
            fallback_pid, fallback_model = fp.id, fmodel
    try:
        body = routes_store.RouteIn(
            provider_id=p.id,
            model=args.model,
            params=params,
            fallback_provider_id=fallback_pid,
            fallback_model=fallback_model,
        )
        await routes_store.upsert_route(args.task, body, "cli")
    except (ValidationError, DomainError) as e:
        raise SystemExit(str(e)) from e
    _out("route", args.task, "->", p.name, args.model, params or "")


async def group_enable(args: argparse.Namespace) -> None:
    async with get_session() as session:
        existing = await session.get(Group, args.group_id)
        name = args.name or (existing.name if existing else "")
    out = await groups_store.upsert_group(
        args.group_id, groups_store.GroupIn(name=name, enabled=not args.disable, settings=None), "cli"
    )
    _out("group", out.group_id, "enabled" if out.enabled else "disabled")


async def admin_add(args: argparse.Namespace) -> None:
    try:
        body = admins_store.AdminIn(kind=args.kind, value=args.value)
        await admins_store.add_admin(body, "cli", ignore_existing=True)
    except (ValidationError, DomainError) as e:
        raise SystemExit(str(e)) from e


async def images_backfill(args: argparse.Namespace) -> None:
    async for total in gallery_collect.backfill(args.days):
        _out("pictures recorded:", total)
    _out("done; the bot downloads them within a minute, the worker embeds them")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m yggdrasil.app.cli")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("provider-add", help="create/update an OpenAI-compatible provider")
    p.add_argument("name")
    p.add_argument("base_url", help="including /v1")
    p.add_argument("--key-env", help="environment variable holding the API key")
    p.add_argument(
        "--format", choices=["openai", "openai_responses", "anthropic"], default="openai", help="chat wire format"
    )
    p.set_defaults(fn=provider_add)

    p = sub.add_parser("provider-refresh", help="fetch /models for a provider")
    p.add_argument("name")
    p.set_defaults(fn=provider_refresh)

    sub.add_parser("provider-list").set_defaults(fn=provider_list)

    p = sub.add_parser("route-set", help="route a task to provider/model")
    p.add_argument("task")
    p.add_argument("provider")
    p.add_argument("model")
    p.add_argument("--param", action="append", help="k=v (JSON values allowed), e.g. temperature=0.3")
    p.add_argument("--fallback", help="provider:model")
    p.set_defaults(fn=route_set)

    p = sub.add_parser("group", help="whitelist a group")
    p.add_argument("group_id", type=int)
    p.add_argument("--name", default="")
    p.add_argument("--disable", action="store_true")
    p.set_defaults(fn=group_enable)

    p = sub.add_parser("admin-add")
    p.add_argument("kind", choices=["qq", "email"])
    p.add_argument("value")
    p.set_defaults(fn=admin_add)

    p = sub.add_parser("images-backfill", help="index the pictures of the messages stored already")
    p.add_argument("--days", type=int, default=35, help="photos of this many days (QQ keeps them about 30)")
    p.set_defaults(fn=images_backfill)

    args = parser.parse_args()

    async def runner() -> None:
        try:
            await args.fn(args)
        finally:
            await dispose_engine()

    asyncio.run(runner())


if __name__ == "__main__":
    main()
