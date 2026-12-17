"""Command trigger rules (``command_triggers``) and the 试匹配 endpoint."""

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

from yggdrasil import runtime
from yggdrasil.admin.auth import Actor
from yggdrasil.admin.common import Ok
from yggdrasil.stores import triggers as triggers_store
from yggdrasil.stores.triggers import HANDLERS, SCOPES, TriggerFields, TriggerIn, TriggerOut
from yggdrasil.triggers.index import MATCH_TYPES, ROLES, TARGETS, MatchInput, TriggerIndex

__all__ = ["HANDLERS", "TriggerFields", "TriggerIn", "TriggerOut", "router"]

router = APIRouter(prefix="/triggers", tags=["triggers"])


class HandlerInfo(BaseModel):
    name: str
    description: str


class TriggerMeta(BaseModel):
    handlers: list[HandlerInfo]
    match_types: list[str]
    targets: list[str]
    roles: list[str]
    scopes: list[str]


@router.get("/meta")
async def get_trigger_meta() -> TriggerMeta:
    return TriggerMeta(
        handlers=[HandlerInfo(name=k, description=v) for k, v in HANDLERS.items()],
        match_types=list(MATCH_TYPES),
        targets=list(TARGETS),
        roles=list(ROLES),
        scopes=list(SCOPES),
    )


@router.get("")
async def list_triggers() -> list[TriggerOut]:
    return await triggers_store.list_triggers()


@router.post("")
async def create_trigger(body: TriggerIn, actor: Actor) -> TriggerOut:
    return await triggers_store.create_trigger(body, actor)


@router.put("/{trigger_id}")
async def update_trigger(trigger_id: int, body: TriggerIn, actor: Actor) -> TriggerOut:
    return await triggers_store.update_trigger(trigger_id, body, actor)


@router.delete("/{trigger_id}")
async def delete_trigger(trigger_id: int, actor: Actor) -> Ok:
    await triggers_store.delete_trigger(trigger_id, actor)
    return Ok()


class TriggerTestIn(BaseModel):
    text: str
    scope: Literal["group", "private"] = "group"
    group_id: int | None = None
    to_me: bool = False
    replied_to_bot: bool = False
    role: Literal["member", "admin", "owner", "superuser"] = "member"


class ResolvedOut(BaseModel):
    handler: str
    rule_id: int
    args: str
    captures: list[str]
    target: str
    cooldown_s: int
    named: bool


class TriggerTestOut(BaseModel):
    resolved: ResolvedOut | None
    snapshot_version: int


@router.post("/test")
async def test_trigger(body: TriggerTestIn) -> TriggerTestOut:
    """Run the exact runtime index against the currently loaded snapshot."""
    snap = runtime.snapshot()
    hit = TriggerIndex(snap).match(
        MatchInput(
            scope=body.scope,
            group_id=body.group_id if body.scope == "group" else None,
            text=body.text,
            to_me=body.to_me or body.scope == "private",
            replied_to_bot=body.replied_to_bot,
            role=body.role,
        )
    )
    resolved = None
    if hit is not None:
        resolved = ResolvedOut(
            handler=hit.handler,
            rule_id=hit.rule_id,
            args=hit.args,
            captures=list(hit.captures),
            target=hit.target,
            cooldown_s=hit.cooldown_s,
            named=hit.named,
        )
    return TriggerTestOut(resolved=resolved, snapshot_version=snap.version)
