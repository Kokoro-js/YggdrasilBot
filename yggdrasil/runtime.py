"""Hot-reloadable runtime configuration.

Readers call :func:`snapshot` (cheap, immutable). Writers (admin API, CLI) change
the database and call :func:`publish_change`; every process listening on the
Redis channel reloads its snapshot.
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import redis.asyncio as aioredis
from sqlalchemy import select

from yggdrasil.config import APP_CONFIG
from yggdrasil.core.log import LOGGER
from yggdrasil.crypto import decrypt
from yggdrasil.db.models import (
    Admin,
    CommandTrigger,
    EmbedSpace,
    Group,
    Prompt,
    PromptVersion,
    Provider,
    SearchProvider,
    SettingsDoc,
    TaskRoute,
)
from yggdrasil.db.session import get_session
from yggdrasil.kv import redis_client
from yggdrasil.llm.catalog import ModelCaps
from yggdrasil.settings import Settings, effective_settings

CHANNEL = "ygg:config"
TOOL_SECRETS_KEY = "tool.secrets"
SKILLS_CONFIG_KEY = "skills.config"


@dataclass(frozen=True, slots=True)
class ToolSecretInfo:
    enabled: bool = False
    base_url: str = ""
    api_key: str | None = None
    headers: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class CustomSkillInfo:
    id: str
    name: str
    description: str
    instructions: str
    defer_loading: bool = True
    handlers: tuple[str, ...] = ("chat",)
    allow_private: bool = True
    enabled: bool = True
    default_active: bool = True


@dataclass(frozen=True, slots=True)
class BuiltinSkillOverrideInfo:
    extra_instructions: str = ""


@dataclass(frozen=True, slots=True)
class ProviderInfo:
    id: int
    name: str
    base_url: str
    api_key: str | None
    headers: dict[str, str]
    enabled: bool
    models: tuple[str, ...]
    api_format: str = "openai"
    caps: dict[str, ModelCaps] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Route:
    task: str
    provider_id: int
    model: str
    params: dict[str, Any]
    fallback_provider_id: int | None
    fallback_model: str | None
    limits: dict[str, Any]


@dataclass(frozen=True, slots=True)
class GroupInfo:
    group_id: int
    name: str
    enabled: bool
    settings_doc: dict[str, Any]


@dataclass(frozen=True, slots=True)
class TriggerRule:
    id: int
    handler: str
    scope: str
    group_id: int | None
    match_type: str
    patterns: tuple[str, ...]
    arg_template: str | None
    require_mention: bool
    target: str
    priority: int
    cooldown_s: int
    allowed_roles: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EmbedSpaceInfo:
    id: int
    provider_id: int
    model: str
    dim: int


@dataclass(frozen=True, slots=True)
class SearchProviderInfo:
    id: int
    name: str
    kind: str
    base_url: str
    api_key: str | None
    enabled: bool
    priority: int
    monthly_limit: int | None
    params: dict[str, Any]


@dataclass(frozen=True)
class Snapshot:
    version: int = 0
    providers: dict[int, ProviderInfo] = field(default_factory=dict)
    routes: dict[str, Route] = field(default_factory=dict)
    groups: dict[int, GroupInfo] = field(default_factory=dict)
    global_settings_doc: dict[str, Any] = field(default_factory=dict)
    triggers: tuple[TriggerRule, ...] = ()
    prompts: dict[str, str] = field(default_factory=dict)
    superusers: frozenset[int] = frozenset()
    admin_emails: frozenset[str] = frozenset()
    embed_space: EmbedSpaceInfo | None = None
    search_providers: tuple[SearchProviderInfo, ...] = ()  # sorted by (priority, id)
    tool_secrets: dict[str, ToolSecretInfo] = field(default_factory=dict)
    custom_skills: dict[str, CustomSkillInfo] = field(default_factory=dict)
    builtin_skill_overrides: dict[str, BuiltinSkillOverrideInfo] = field(default_factory=dict)
    _settings_cache: dict[int | None, Settings] = field(default_factory=dict, repr=False)

    def settings(self, group_id: int | None = None) -> Settings:
        cached = self._settings_cache.get(group_id)
        if cached is None:
            group = self.groups.get(group_id) if group_id is not None else None
            cached = effective_settings(self.global_settings_doc, group.settings_doc if group else None)
            self._settings_cache[group_id] = cached
        return cached

    def group_enabled(self, group_id: int) -> bool:
        group = self.groups.get(group_id)
        return group is not None and group.enabled


_snapshot = Snapshot()
_listeners: list[Callable[[Snapshot], Awaitable[None] | None]] = []


def snapshot() -> Snapshot:
    return _snapshot


def on_reload(fn: Callable[[Snapshot], Awaitable[None] | None]) -> None:
    """Register a callback run after every reload (e.g. recompiling the trigger index)."""
    _listeners.append(fn)


async def load() -> Snapshot:
    global _snapshot
    async with get_session() as session:
        providers = {}
        for p in (await session.scalars(select(Provider))).all():
            providers[p.id] = ProviderInfo(
                p.id,
                p.name,
                p.base_url.rstrip("/"),
                _decrypt_key(p.api_key_enc, p.name),
                dict(p.headers),
                p.enabled,
                tuple(p.models or ()),
                p.api_format,
                {m: ModelCaps.model_validate(c) for m, c in (p.model_caps or {}).items()},
            )
        search_providers = tuple(
            SearchProviderInfo(
                s.id,
                s.name,
                s.kind,
                s.base_url.rstrip("/"),
                _decrypt_key(s.api_key_enc, s.name),
                s.enabled,
                s.priority,
                s.monthly_limit,
                dict(s.params),
            )
            for s in (
                await session.scalars(select(SearchProvider).order_by(SearchProvider.priority, SearchProvider.id))
            ).all()
        )
        routes = {
            r.task: Route(
                r.task, r.provider_id, r.model, dict(r.params), r.fallback_provider_id, r.fallback_model, dict(r.limits)
            )
            for r in (await session.scalars(select(TaskRoute))).all()
        }
        groups = {
            g.group_id: GroupInfo(g.group_id, g.name, g.enabled, dict(g.settings))
            for g in (await session.scalars(select(Group))).all()
        }
        doc = await session.get(SettingsDoc, "global")
        secrets_doc = await session.get(SettingsDoc, TOOL_SECRETS_KEY)
        skills_doc = await session.get(SettingsDoc, SKILLS_CONFIG_KEY)
        triggers = tuple(
            TriggerRule(
                t.id,
                t.handler,
                t.scope,
                t.group_id,
                t.match_type,
                tuple(t.patterns),
                t.arg_template,
                t.require_mention,
                t.target,
                t.priority,
                t.cooldown_s,
                tuple(t.allowed_roles),
            )
            for t in (
                await session.scalars(select(CommandTrigger).where(CommandTrigger.enabled).order_by(CommandTrigger.id))
            ).all()
        )
        prompt_rows = await session.execute(
            select(Prompt.key, PromptVersion.body).join(PromptVersion, PromptVersion.id == Prompt.active_version_id)
        )
        prompts = dict(prompt_rows.all())
        admins = (await session.scalars(select(Admin))).all()
        space = await session.scalar(select(EmbedSpace).where(EmbedSpace.active))

    superusers = {int(a.value) for a in admins if a.kind == "qq"} | set(APP_CONFIG.bootstrap_superusers)
    emails = {a.value.lower() for a in admins if a.kind == "email"} | {
        e.lower() for e in APP_CONFIG.bootstrap_admin_emails
    }
    tool_secrets = _parse_tool_secrets(secrets_doc.value if secrets_doc else {})
    custom_skills, builtin_skill_overrides = _parse_skills_config(skills_doc.value if skills_doc else {})
    _snapshot = Snapshot(
        version=_snapshot.version + 1,
        providers=providers,
        routes=routes,
        groups=groups,
        global_settings_doc=dict(doc.value) if doc else {},
        triggers=triggers,
        prompts=prompts,
        superusers=frozenset(superusers),
        admin_emails=frozenset(emails),
        embed_space=EmbedSpaceInfo(space.id, space.provider_id, space.model, space.dim) if space else None,
        search_providers=search_providers,
        tool_secrets=tool_secrets,
        custom_skills=custom_skills,
        builtin_skill_overrides=builtin_skill_overrides,
    )
    for fn in _listeners:
        result = fn(_snapshot)
        if asyncio.iscoroutine(result):
            await result
    LOGGER.info(
        "runtime config v{} loaded: {} providers, {} routes, {} groups, {} triggers",
        _snapshot.version,
        len(providers),
        len(routes),
        len(groups),
        len(triggers),
    )
    return _snapshot


def _decrypt_key(enc: bytes | None, owner: str) -> str | None:
    if not enc:
        return None
    try:
        return decrypt(enc)
    except Exception:
        LOGGER.error("cannot decrypt api key of {} (YGG_SECRET_KEY changed?)", owner)
        return None


def _parse_tool_secrets(raw: Any) -> dict[str, ToolSecretInfo]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, ToolSecretInfo] = {}
    for tool_id, item in raw.items():
        if not isinstance(tool_id, str) or not isinstance(item, dict):
            continue
        enc_raw = item.get("api_key_enc")
        enc_bytes = enc_raw.encode() if isinstance(enc_raw, str) and enc_raw else None
        headers_raw = item.get("headers")
        headers = (
            {str(k): str(v) for k, v in headers_raw.items() if str(k).strip()} if isinstance(headers_raw, dict) else {}
        )
        out[tool_id] = ToolSecretInfo(
            enabled=bool(item.get("enabled", False)),
            base_url=str(item.get("base_url") or "").strip().rstrip("/"),
            api_key=_decrypt_key(enc_bytes, f"tool:{tool_id}"),
            headers=headers,
        )
    return out


def _parse_skills_config(raw: Any) -> tuple[dict[str, CustomSkillInfo], dict[str, BuiltinSkillOverrideInfo]]:
    if not isinstance(raw, dict):
        return {}, {}
    custom: dict[str, CustomSkillInfo] = {}
    for item in raw.get("custom") or ():
        if not isinstance(item, dict):
            continue
        sid = str(item.get("id") or "").strip()
        if not sid or ":" in sid:
            continue
        handlers_raw = item.get("handlers")
        handlers = (
            tuple(str(h) for h in handlers_raw if h in ("chat", "tldr"))
            if isinstance(handlers_raw, list)
            else ("chat",)
        )
        custom[sid] = CustomSkillInfo(
            id=sid,
            name=str(item.get("name") or sid).strip() or sid,
            description=str(item.get("description") or "").strip(),
            instructions=str(item.get("instructions") or "").strip(),
            defer_loading=bool(item.get("defer_loading", True)),
            handlers=handlers or ("chat",),
            allow_private=bool(item.get("allow_private", True)),
            enabled=bool(item.get("enabled", True)),
            default_active=bool(item.get("default_active", True)),
        )
    overrides: dict[str, BuiltinSkillOverrideInfo] = {}
    raw_overrides = raw.get("builtin_overrides")
    if isinstance(raw_overrides, dict):
        for sid, item in raw_overrides.items():
            if not isinstance(sid, str) or not isinstance(item, dict):
                continue
            extra_text = str(item.get("extra_instructions") or "").strip()
            overrides[sid] = BuiltinSkillOverrideInfo(extra_instructions=extra_text)
    return custom, overrides


async def publish_change(reason: str) -> None:
    await redis_client().publish(CHANNEL, reason)


async def listen_forever() -> None:
    """Reload on every published change. Reconnects with backoff."""
    delay = 1.0
    while True:
        try:
            pubsub = aioredis.Redis.from_pool(redis_client().connection_pool).pubsub()
            await pubsub.subscribe(CHANNEL)
            delay = 1.0
            async for message in pubsub.listen():
                if message.get("type") != "message":
                    continue
                LOGGER.info("config change: {}", message.get("data"))
                try:
                    await load()
                except Exception:
                    LOGGER.exception("config reload failed")
        except asyncio.CancelledError:
            raise
        except Exception:
            LOGGER.exception("config listener error; retrying in {}s", delay)
            await asyncio.sleep(delay)
            delay = min(delay * 2, 30)
