"""Background job records: ``Job``, where it lives in Redis, and the status texts chat, reports and the console show.

``ygg:sandbox:job:<id>`` (a hash) holds the record, ``ygg:sandbox:jobs:running:<gid>`` the group's running jobs
(the concurrency limit), ``ygg:sandbox:jobs:group:<gid>`` the group's history and ``ygg:sandbox:jobs:active`` every
job the poller (``domain.jobs.runner``) still has to look at (running, or its report pending). While a job runs,
its supervisor pid sits in its workspace's keep hash under ``job:<id>``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from pydantic import Json, TypeAdapter, ValidationError

from yggdrasil.core.log import LOGGER
from yggdrasil.sandbox.backend import DEFAULT_ROOT
from yggdrasil.sandbox.state import JOB_KEY_PREFIX, Opt

JOBS_ROOT = f"{DEFAULT_ROOT}/.ygg/jobs"

ACTIVE_KEY = "ygg:sandbox:jobs:active"
RUNNING_PREFIX = "ygg:sandbox:jobs:running:"
GROUP_PREFIX = "ygg:sandbox:jobs:group:"
LOCK_PREFIX = "ygg:sandbox:joblock:"

RETENTION_S = 7 * 86400
"""How long a settled job's Redis record stays (the chat ``jobs`` tool reads it); the archive keeps it for good."""

JobKind = Literal["command", "agent"]
JobStatus = Literal["starting", "running", "succeeded", "failed", "timeout", "cancelled"]
ReportState = Literal["", "pending", "running", "done", "skipped", "failed"]
TERMINAL: frozenset[str] = frozenset({"succeeded", "failed", "timeout", "cancelled"})
STATUS_TEXT = {
    "starting": "启动中",
    "running": "运行中",
    "succeeded": "已完成",
    "failed": "失败",
    "timeout": "超时",
    "cancelled": "已取消",
}


def job_dir(job_id: str) -> str:
    return f"{JOBS_ROOT}/{job_id}"


def events_key(job_id: str) -> str:
    return f"{JOB_KEY_PREFIX}{job_id}:events"


def running_key(group_id: int) -> str:
    return f"{RUNNING_PREFIX}{group_id}"


def group_key(group_id: int) -> str:
    return f"{GROUP_PREFIX}{group_id}"


def keep_field(job_id: str) -> str:
    return f"job:{job_id}"


def fmt_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds} 秒"
    if seconds < 3600:
        return f"{seconds // 60} 分 {seconds % 60} 秒"
    return f"{seconds // 3600} 小时 {seconds % 3600 // 60} 分"


@dataclass(frozen=True)
class Requester:
    """Who started a job, from where: the report replies to ``trigger_message_id``. ``handles`` (``Handles.dump``) and
    ``tools`` are the requesting run's handles and tool bridge tools, so the job's code can use both."""

    group_id: int
    user_id: int
    trigger_message_id: int | None
    invocation_id: str | None
    request_text: str
    handles: dict[str, Any] = field(default_factory=dict)
    tools: tuple[str, ...] = ()


@dataclass
class Job:
    """The field types also say how ``from_hash`` reads the Redis hash: ``Opt`` stores None as "", ``Json`` as JSON."""

    id: str
    group_id: int
    user_id: int
    trigger_message_id: Opt[int]
    invocation_id: Opt[str]
    request_text: str
    title: str
    spec: str  # the script
    workspace: str  # the workspace's name in its group
    claim: str
    created_at: float
    deadline: float
    kind: JobKind = "command"  # "agent" only in the archive: tasks of the coding agent there was until 2026-12
    status: JobStatus = "starting"
    pid: Opt[int] = None
    ended_at: Opt[float] = None
    exit_code: Opt[int] = None
    result: str = ""
    error: str = ""
    handles: Json[dict[str, Any]] = field(default_factory=dict)  # the requesting run's handles (Handles.dump)
    renewed_at: float = 0.0
    cancel: str = ""  # who asked to cancel: "chat:<qq>" / "admin:<email>"; written only by ``cancel``
    report: ReportState = ""
    report_at: float = 0.0
    report_attempts: int = 0
    report_invocation: str = ""

    @property
    def dir(self) -> str:
        return job_dir(self.id)

    @property
    def running(self) -> bool:
        return self.status in ("starting", "running")

    def to_hash(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for key, value in asdict(self).items():
            if isinstance(value, (list, dict)):
                out[key] = json.dumps(value, ensure_ascii=False)
            elif value is None:
                out[key] = ""
            else:
                out[key] = str(value) if not isinstance(value, float) else repr(value)
        return out

    @classmethod
    def from_hash(cls, data: dict[str, str]) -> Job | None:
        try:
            # The first archived jobs had no workspace name.
            return _JOB.validate_python({"workspace": "", **data})
        except ValidationError:
            LOGGER.warning("unreadable job record {}", data.get("id"))
            return None


_JOB = TypeAdapter(Job)


@dataclass(frozen=True)
class JobEvent:
    at: float
    text: str


class ReportDeferred(Exception):
    """The report cannot start now (no bot connection, the requester's queue is full); retry later."""
