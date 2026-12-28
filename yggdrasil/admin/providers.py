"""OpenAI-compatible providers: CRUD, connectivity test, balance, model list + capability refresh, aliases, manual
capabilities; and the list of models the capability catalog leaves out (twins)."""

from datetime import UTC, datetime

import httpx
from fastapi import APIRouter
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from yggdrasil.admin.auth import Actor
from yggdrasil.admin.common import NEEDS_CONFIRM, Ok, change, conflict, not_found, unavailable, unprocessable
from yggdrasil.crypto import decrypt, encrypt, mask
from yggdrasil.db.models import Provider, SettingsDoc
from yggdrasil.db.session import get_session
from yggdrasil.llm.balance import BalanceError, BalanceOut, BalanceUnsupported, fetch_balance
from yggdrasil.llm.catalog import Catalog, ManualCaps, ModelCaps, load_catalog
from yggdrasil.llm.registry import ApiFormat
from yggdrasil.stores.providers import TWINS_KEY, ProviderProbe, apply_caps, fetch_models, load_twins, other_host

router = APIRouter(prefix="/providers", tags=["providers"])
catalog_router = APIRouter(prefix="/model-catalog", tags=["providers"])


class ProviderOut(BaseModel):
    id: int
    name: str
    base_url: str
    api_key_masked: str | None
    balance_key_masked: str | None
    headers: dict[str, str]
    enabled: bool
    api_format: str
    models: list[str]
    models_fetched_at: datetime | None
    model_aliases: dict[str, str]
    model_caps: dict[str, ModelCaps]
    manual_caps: dict[str, ManualCaps]
    created_at: datetime
    updated_at: datetime


class ProviderIn(BaseModel):
    name: str = Field(min_length=1)
    base_url: str = Field(min_length=1, pattern=r"^https?://")
    # Empty / omitted keeps the stored key on update.
    api_key: str | None = None
    clear_api_key: bool = False
    # Optional key used only to read the account balance (OpenRouter management key); write-only like api_key.
    balance_key: str | None = None
    clear_balance_key: bool = False
    headers: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True
    # Chat protocol: OpenAI Chat Completions, OpenAI Responses, or Anthropic-native /v1/messages.
    api_format: ApiFormat = "openai"


def _masked(enc: bytes | None) -> str | None:
    if not enc:
        return None
    try:
        return mask(decrypt(enc))
    except Exception:
        return "…(无法解密)"


def _out(p: Provider) -> ProviderOut:
    return ProviderOut(
        id=p.id,
        name=p.name,
        base_url=p.base_url,
        api_key_masked=_masked(p.api_key_enc),
        balance_key_masked=_masked(p.balance_key_enc),
        headers=dict(p.headers),
        enabled=p.enabled,
        api_format=p.api_format,
        models=[str(m) for m in p.models or ()],
        models_fetched_at=p.models_fetched_at,
        model_aliases={str(k): str(v) for k, v in (p.model_aliases or {}).items()},
        model_caps={k: ModelCaps.model_validate(v) for k, v in (p.model_caps or {}).items()},
        manual_caps={str(k): ManualCaps.model_validate(v) for k, v in (p.manual_caps or {}).items()},
        created_at=p.created_at,
        updated_at=p.updated_at,
    )


def _apply(p: Provider, body: ProviderIn) -> None:
    new_url = body.base_url.strip().rstrip("/")
    if p.id is not None and other_host(p.base_url, new_url):
        if p.api_key_enc and not (body.api_key or body.clear_api_key):
            raise unprocessable("修改 base_url 的域名或协议时，请重新填写或清空 api_key")
        if p.balance_key_enc and not (body.balance_key or body.clear_balance_key):
            raise unprocessable("修改 base_url 的域名或协议时，请重新填写或清空 balance_key")
    p.name = body.name.strip()
    p.base_url = new_url
    p.headers = body.headers
    p.enabled = body.enabled
    p.api_format = body.api_format
    if body.clear_api_key:
        p.api_key_enc = None
    elif body.api_key:
        p.api_key_enc = encrypt(body.api_key.strip())
    if body.clear_balance_key:
        p.balance_key_enc = None
    elif body.balance_key:
        p.balance_key_enc = encrypt(body.balance_key.strip())


@router.get("")
async def list_providers() -> list[ProviderOut]:
    async with get_session() as s:
        return [_out(p) for p in (await s.scalars(select(Provider).order_by(Provider.id))).all()]


@router.post("")
async def create_provider(body: ProviderIn, actor: Actor) -> ProviderOut:
    try:
        async with change(actor, "provider", "create") as c:
            p = Provider(models=[])
            _apply(p, body)
            c.session.add(p)
            await c.session.flush()
            await c.session.refresh(p)
            c.entity_id, c.detail = str(p.id), {"name": p.name, "base_url": p.base_url}
    except IntegrityError as e:
        raise conflict(f"名称 {body.name} 已存在") from e
    return _out(p)


@router.put("/{provider_id}")
async def update_provider(provider_id: int, body: ProviderIn, actor: Actor) -> ProviderOut:
    try:
        async with change(actor, "provider", "update", provider_id) as c:
            p = await c.session.get(Provider, provider_id)
            if p is None:
                raise not_found("provider ")
            _apply(p, body)
            c.detail = {
                "name": p.name,
                "base_url": p.base_url,
                "enabled": p.enabled,
                "api_format": p.api_format,
                "key_changed": bool(body.api_key) or body.clear_api_key,
                "balance_key_changed": bool(body.balance_key) or body.clear_balance_key,
            }
            await c.session.flush()
            await c.session.refresh(p)
    except IntegrityError as e:
        raise conflict(f"名称 {body.name} 已存在") from e
    return _out(p)


@router.delete("/{provider_id}", openapi_extra=NEEDS_CONFIRM)
async def delete_provider(provider_id: int, actor: Actor) -> Ok:
    try:
        async with change(actor, "provider", "delete", provider_id) as c:
            p = await c.session.get(Provider, provider_id)
            if p is None:
                raise not_found("provider ")
            c.detail = {"name": p.name}
            await c.session.delete(p)
            await c.session.flush()
    except IntegrityError as e:
        raise conflict("仍有模型路由或向量空间在使用这个 provider") from e
    return Ok()


@router.post("/{provider_id}/test")
async def test_provider(provider_id: int) -> ProviderProbe:
    async with get_session() as s:
        p = await s.get(Provider, provider_id)
        if p is None:
            raise not_found("provider ")
    probe, _, _ = await fetch_models(p)
    return probe


@router.get("/{provider_id}/balance")
async def get_provider_balance(provider_id: int) -> BalanceOut:
    """Account balance: DeepSeek, OpenRouter (credits with the balance key, else the API key's limit), new-api."""
    async with get_session() as s:
        p = await s.get(Provider, provider_id)
        if p is None:
            raise not_found("provider ")
    try:
        api_key = decrypt(p.api_key_enc) if p.api_key_enc else None
        balance_key = decrypt(p.balance_key_enc) if p.balance_key_enc else None
    except Exception as e:
        raise unprocessable("无法解密已存储的 key") from e
    try:
        return await fetch_balance(p.base_url, api_key, balance_key=balance_key, headers=p.headers)
    except BalanceUnsupported as e:
        raise unprocessable(str(e)) from e
    except BalanceError as e:
        raise unavailable(str(e)) from e


class RefreshResult(BaseModel):
    probe: ProviderProbe
    provider: ProviderOut
    catalog_error: str | None = None  # models.dev unreachable: capabilities kept from the last refresh


async def _catalog() -> tuple[Catalog | None, str | None]:
    """models.dev catalog, or an error text (callers then keep the stored capabilities)."""
    try:
        return await load_catalog(), None
    except (httpx.HTTPError, ValueError) as e:
        return None, f"无法获取 models.dev 能力目录: {type(e).__name__}: {e}"


@router.post("/{provider_id}/refresh-models")
async def refresh_provider_models(provider_id: int, actor: Actor) -> RefreshResult:
    async with get_session() as s:
        p = await s.get(Provider, provider_id)
        if p is None:
            raise not_found("provider ")
    probe, ids, upstream = await fetch_models(p)
    catalog, catalog_error = await _catalog()
    if not probe.ok:
        return RefreshResult(probe=probe, provider=_out(p))
    async with change(actor, "provider", "refresh_models", provider_id) as c:
        p = await c.session.get(Provider, provider_id)
        if p is None:
            raise not_found("provider ")
        p.models = ids
        p.upstream_caps = upstream
        p.models_fetched_at = datetime.now(UTC)
        apply_caps(p, catalog, await load_twins(c.session))
        c.detail = {"count": len(ids), "with_caps": len(p.model_caps), "upstream_caps": len(upstream)}
        await c.session.flush()
        await c.session.refresh(p)
    return RefreshResult(probe=probe, provider=_out(p), catalog_error=catalog_error)


class AliasesIn(BaseModel):
    # provider model id -> models.dev id ("anthropic/claude-sonnet-5-5" or a bare "claude-sonnet-5-5")
    aliases: dict[str, str]


class CapsResult(BaseModel):
    provider: ProviderOut
    catalog_error: str | None = None  # models.dev unreachable: see ``apply_caps`` for what is kept


class AliasesResult(CapsResult):
    unmatched: list[str] = Field(default_factory=list)  # aliased ids the catalog still can't resolve


@router.put("/{provider_id}/aliases")
async def set_provider_aliases(provider_id: int, body: AliasesIn, actor: Actor) -> AliasesResult:
    aliases = {k.strip(): v.strip() for k, v in body.aliases.items() if k.strip() and v.strip()}
    catalog, catalog_error = await _catalog()
    async with change(actor, "provider", "set_aliases", provider_id) as c:
        p = await c.session.get(Provider, provider_id)
        if p is None:
            raise not_found("provider ")
        p.model_aliases = aliases
        apply_caps(p, catalog, await load_twins(c.session))
        c.detail = {"aliases": aliases}
        await c.session.flush()
        await c.session.refresh(p)
    unmatched = [] if catalog_error else sorted(k for k in aliases if k not in (p.model_caps or {}))
    return AliasesResult(provider=_out(p), catalog_error=catalog_error, unmatched=unmatched)


class ManualCapsIn(BaseModel):
    model: str = Field(pattern=r"\S")
    caps: ManualCaps | None  # None: back to the alias and the catalogs


@router.put("/{provider_id}/manual-caps")
async def set_provider_manual_caps(provider_id: int, body: ManualCapsIn, actor: Actor) -> CapsResult:
    """One model's capabilities typed in by hand: they win over its alias, the provider's own list and models.dev."""
    model = body.model.strip()
    catalog, catalog_error = await _catalog()
    async with change(actor, "provider", "set_manual_caps", provider_id) as c:
        p = await c.session.get(Provider, provider_id)
        if p is None:
            raise not_found("provider ")
        manual = dict(p.manual_caps or {})
        if body.caps is None:
            manual.pop(model, None)
        else:
            manual[model] = body.caps.model_dump()
        p.manual_caps = manual
        apply_caps(p, catalog, await load_twins(c.session))
        c.detail = {"model": model, "caps": manual.get(model)}
        await c.session.flush()
        await c.session.refresh(p)
    return CapsResult(provider=_out(p), catalog_error=catalog_error)


class Twin(BaseModel):
    model: str  # a part of the id of a model models.dev leaves out: "claude-opus-5-6", "claude-mythos-"
    same_as: str  # what stands in its place in the id of the listed model: "claude-opus-5-5", "claude-fable-"


class TwinsDoc(BaseModel):
    twins: list[Twin]


class TwinsResult(TwinsDoc):
    catalog_error: str | None = None  # models.dev unreachable: capabilities follow at each provider's next refresh


@catalog_router.get("/twins")
async def get_model_twins() -> TwinsDoc:
    async with get_session() as s:
        return TwinsDoc(twins=[Twin(model=name, same_as=twin) for name, twin in await load_twins(s)])


@catalog_router.put("/twins")
async def set_model_twins(body: TwinsDoc, actor: Actor) -> TwinsResult:
    """Replace the list and recompute every provider's capabilities with it."""
    twins = [(t.model.strip().lower(), t.same_as.strip().lower()) for t in body.twins]
    if any(not name or not twin for name, twin in twins):
        raise unprocessable("每一条的两栏都要填")
    if same := [name for name, twin in twins if name == twin]:
        raise unprocessable(f"两栏不能相同：{'、'.join(same)}")
    names = [name for name, _ in twins]
    if repeated := sorted({name for name in names if names.count(name) > 1}):
        raise unprocessable(f"重复的条目：{'、'.join(repeated)}")
    catalog, catalog_error = await _catalog()
    async with change(actor, "model_catalog", "set_twins") as c:
        value = {"twins": [list(t) for t in twins]}
        doc = await c.session.get(SettingsDoc, TWINS_KEY)
        if doc is None:
            c.session.add(SettingsDoc(key=TWINS_KEY, value=value))
        else:
            doc.value = value
        if catalog is not None:
            for p in (await c.session.scalars(select(Provider))).all():
                apply_caps(p, catalog, twins)
        c.detail = value
    return TwinsResult(twins=[Twin(model=name, same_as=twin) for name, twin in twins], catalog_error=catalog_error)
