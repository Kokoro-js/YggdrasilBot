"""Workspace records, their Redis encoding, and the pure rules around them (names, renewal, links).

A group has a few named workspaces, one per topic: ``(group_id, name)`` identifies one. Its record is the hash
``ygg:sandbox:ws:<gid>:<name>``; ``ygg:sandbox:wsidx:<gid>`` is the set of the group's names. A record without a
claim is *pending*: reserved by ``open_workspace(new=True)`` (or emptied by a reset), its pod is created on first
use; pending records carry a TTL so an unused reservation frees its slot by itself.
"""

from __future__ import annotations

import json
import re
import secrets
import string
from dataclasses import asdict, dataclass, field
from typing import Annotated

from pydantic import BeforeValidator, Json, TypeAdapter, ValidationError

type Opt[T] = Annotated[T | None, BeforeValidator(lambda v: None if v == "" else v)]
"""A field of a Redis hash that stores ``None`` as ""."""

WS_KEY_PREFIX = "ygg:sandbox:ws:"
INDEX_KEY_PREFIX = "ygg:sandbox:wsidx:"
LOCK_KEY_PREFIX = "ygg:sandbox:lock:"
GROUP_LOCK_KEY_PREFIX = "ygg:sandbox:grouplock:"
KEEP_KEY_PREFIX = "ygg:sandbox:keep:"
LEASE_KEY_PREFIX = "ygg:sandbox:leases:"
JOB_KEY_PREFIX = "ygg:sandbox:job:"
RESERVED_PORTS = frozenset({8080, 9090})
"""sandboxd's REST and gRPC ports, never exposed."""
NAME_MAX = 32
DESCRIPTION_MAX = 200

_ALNUM = string.ascii_lowercase + string.digits
# A Kubernetes label value as well (the claim's ``yggdrasil/workspace`` label): no trailing '-'.
_NAME = re.compile(rf"[a-z0-9](?:[a-z0-9-]{{0,{NAME_MAX - 2}}}[a-z0-9])?")
_CLAIM_MAX = 63
_CLAIM_SUFFIX = 6


def ws_key(group_id: int, name: str) -> str:
    return f"{WS_KEY_PREFIX}{group_id}:{name}"


def parse_ws_key(key: str) -> tuple[int, str] | None:
    """``(group_id, name)`` of a workspace record key; ``None`` for anything else."""
    gid, sep, name = key.removeprefix(WS_KEY_PREFIX).partition(":")
    if not sep or not valid_name(name):
        return None
    try:
        return int(gid), name
    except ValueError:
        return None


def job_key(job_id: str) -> str:
    """The record of a background job, whose title says what keeps a workspace alive."""
    return f"{JOB_KEY_PREFIX}{job_id}"


def index_key(group_id: int) -> str:
    """Set of the group's workspace names (members whose record expired are pruned on read)."""
    return f"{INDEX_KEY_PREFIX}{group_id}"


def lock_key(group_id: int, name: str) -> str:
    """Held while attaching to a workspace and during its last release (reap, pending recreate)."""
    return f"{LOCK_KEY_PREFIX}{group_id}:{name}"


def group_lock_key(group_id: int) -> str:
    """Held while reserving a new workspace, so the per-group cap holds across invocations and replicas."""
    return f"{GROUP_LOCK_KEY_PREFIX}{group_id}"


def keep_key(group_id: int, name: str) -> str:
    """Hash of processes the end-of-invocation reap must spare: ``kernel`` -> pid, ``job:<id>`` -> pid."""
    return f"{KEEP_KEY_PREFIX}{group_id}:{name}"


def leases_key(group_id: int, name: str) -> str:
    """Sorted set of the invocations using the workspace (member = lease id, score = expiry epoch)."""
    return f"{LEASE_KEY_PREFIX}{group_id}:{name}"


def valid_name(name: str) -> bool:
    return _NAME.fullmatch(name) is not None


def name_error(name: str) -> str | None:
    """The Chinese reason ``name`` cannot name a workspace, or ``None`` when it can."""
    if valid_name(name):
        return None
    return (
        f"工作区名字「{name}」不合规：只能用小写字母、数字和 -，以字母或数字开头和结尾，最长 {NAME_MAX} 个字符"
        "（例如 pelican-game）"
    )


def clean_description(text: str) -> str:
    """One line of at most ``DESCRIPTION_MAX`` characters."""
    return " ".join(text.split())[:DESCRIPTION_MAX]


def random_id(n: int) -> str:
    return "".join(secrets.choice(_ALNUM) for _ in range(n))


def claim_name(group_id: int, name: str) -> str:
    """``ygg-sbx-<gid>-<name>-<random>``, the name cut so the whole fits a 63-character object name."""
    prefix = f"ygg-sbx-{group_id}-"
    room = _CLAIM_MAX - len(prefix) - 1 - _CLAIM_SUFFIX
    trimmed = name[: max(room, 0)].rstrip("-")
    middle = f"{trimmed}-" if trimmed else ""
    return f"{prefix}{middle}{random_id(_CLAIM_SUFFIX)}"


def link_id() -> str:
    return random_id(10)


def link_name(link: str) -> str:
    """Service/IngressRoute name and public subdomain of a link: ``sbx-<id>``."""
    return f"sbx-{link}"


def validate_port(port: int) -> str | None:
    """Return the Chinese reason ``port`` cannot be exposed, or ``None`` when it can."""
    if type(port) is not int or not 1024 <= port <= 65535:
        return "端口必须在 1024–65535 之间"
    if port in RESERVED_PORTS:
        return f"端口 {port} 是沙箱服务自己用的，换一个"
    return None


def shutdown_at(*, now: float, max_until: float, idle_s: float, has_links: bool) -> float:
    """The claim's next ``shutdownTime``: idle timeout from now, or the hard cap ``max_until`` while links are
    live; never past ``max_until``."""
    return max_until if has_links else min(now + idle_s, max_until)


@dataclass(frozen=True)
class LinkRecord:
    """A public link: its Kubernetes object id and the listener's process (pid and process group, both spared by the
    end-of-invocation reap) included."""

    id: str
    port: int
    url: str
    command: str
    created_at: float
    pgid: int | None
    pid: int | None = None


@dataclass
class Mapping:
    """A workspace: the hash ``ygg:sandbox:ws:<gid>:<name>``, plus who uses it (``active``, ``jobs``) when it was
    read. ``claim`` is "" while the workspace is pending. ``max_until`` is the hard cap on the claim's lifetime:
    creation plus the max age, pushed out when a background job starts in it."""

    group_id: int
    name: str
    description: str
    claim: str
    sandbox: Opt[str]
    pod_ip: str
    created_at: float
    last_used: float
    expires_at: float
    max_until: float
    recreate: bool = False
    links: Json[list[LinkRecord]] = field(default_factory=list)
    active: int = 0
    """How many invocations hold a lease on it (its leases set)."""
    jobs: tuple[str, ...] = ()
    """Ids of the background jobs running in it (its keep hash)."""

    @property
    def pending(self) -> bool:
        """Reserved or reset, no pod yet: created on first use."""
        return not self.claim

    def to_hash(self) -> dict[str, str]:
        return {
            "name": self.name,
            "description": self.description,
            "claim": self.claim,
            "sandbox": self.sandbox or "",
            "pod_ip": self.pod_ip,
            "created_at": repr(self.created_at),
            "last_used": repr(self.last_used),
            "expires_at": repr(self.expires_at),
            "max_until": repr(self.max_until),
            "recreate": "1" if self.recreate else "0",
            "links": links_json(self.links),
        }

    @classmethod
    def from_hash(
        cls, group_id: int, data: dict[str, str], *, active: int = 0, jobs: tuple[str, ...] = ()
    ) -> Mapping | None:
        """Decode a stored hash; ``None`` for an empty or unusable one."""
        if not valid_name(data.get("name", "")):
            return None
        try:
            return _MAPPING.validate_python({**data, "group_id": group_id, "active": active, "jobs": jobs})
        except ValidationError:
            return None


_MAPPING = TypeAdapter(Mapping)


def links_json(links: list[LinkRecord]) -> str:
    return json.dumps([asdict(x) for x in links], ensure_ascii=False)
