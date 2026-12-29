"""Background jobs in the admin API: running ones from Redis and finished ones from the archive, in one list."""

import time
from typing import Any

import fakeredis
import httpx
import pytest

from tests.support.groups import fresh_group
from tests.support.jobs import job
from yggdrasil.core.db.models import Transcript
from yggdrasil.core.db.session import get_session
from yggdrasil.domain.jobs import archive
from yggdrasil.domain.jobs.model import ACTIVE_KEY, Job, JobEvent
from yggdrasil.sandbox.state import job_key

pytestmark = pytest.mark.db

GROUP, OTHER = fresh_group(), fresh_group()


def _ended(job_id: str, status: str, *, ago: float, group: int = GROUP, **fields: Any) -> Job:
    """A job that began ``ago`` seconds ago and took a minute."""
    began = time.time() - ago
    return job(group, id=job_id, status=status, created_at=began, ended_at=began + 60, **fields)


@pytest.fixture
async def jobs(fake_redis: fakeredis.FakeAsyncRedis) -> None:
    """``reporting`` is archived while its Redis record is still active: the moment between archiving and settling."""
    running = job(GROUP, id="running", status="running", title="训练")
    reporting = _ended("reporting", "succeeded", ago=50)
    done = _ended("done", "succeeded", ago=100, spec="python train.py", result="loss 0.3")
    for live in (running, reporting):
        await fake_redis.hset(job_key(live.id), mapping=live.to_hash())  # pyright: ignore[reportArgumentType, reportGeneralTypeIssues]
        await fake_redis.sadd(ACTIVE_KEY, live.id)  # pyright: ignore[reportGeneralTypeIssues]
    events = [JobEvent(at=time.time() - 90 + i, text=f"事件 {i}") for i in range(50)]
    for finished in (done, _ended("failed", "failed", ago=200, group=OTHER, title="爬虫"), reporting):
        await archive.archive_job(finished, events)


async def _list(client: httpx.AsyncClient, **params: str | int) -> tuple[list[str], int]:
    r = await client.get("/api/sandbox/jobs", params=params)
    assert r.status_code == 200
    body = r.json()
    return [i["id"] for i in body["items"]], body["total"]


@pytest.mark.usefixtures("jobs")
async def test_running_jobs_come_first_then_the_archive_without_duplicates(client: httpx.AsyncClient) -> None:
    assert await _list(client) == (["running", "reporting", "done", "failed"], 4)
    # Paging crosses from the live part into the archive.
    assert (await _list(client, limit=2, offset=1))[0] == ["reporting", "done"]


@pytest.mark.usefixtures("jobs")
async def test_filters_apply_to_live_and_archived_jobs(client: httpx.AsyncClient) -> None:
    assert (await _list(client, status="running"))[0] == ["running"]
    assert (await _list(client, status="failed"))[0] == ["failed"]
    assert (await _list(client, group_id=OTHER))[0] == ["failed"]
    assert (await _list(client, q="训练"))[0] == ["running"]
    assert (await _list(client, q="爬虫"))[0] == ["failed"]


@pytest.mark.usefixtures("jobs")
async def test_detail_of_an_archived_job_has_its_whole_event_log(client: httpx.AsyncClient) -> None:
    r = await client.get("/api/sandbox/jobs/done")
    assert r.status_code == 200
    body = r.json()
    assert (body["status"], body["result"], body["spec"]) == ("succeeded", "loss 0.3", "python train.py")
    assert [e["text"] for e in body["events"]] == [f"事件 {i}" for i in range(50)]
    running = (await client.get("/api/sandbox/jobs/running")).json()
    assert running["status"] == "running"
    assert (await client.get("/api/sandbox/jobs/nope")).status_code == 404


@pytest.mark.usefixtures("jobs")
async def test_command_job_transcript_is_the_script_and_its_output(client: httpx.AsyncClient) -> None:
    body = (await client.get("/api/sandbox/jobs/done/transcript")).json()
    assert (body["source"], body["live"]) == ("command", False)
    entries = body["entries"]
    assert [e["kind"] for e in entries] == ["user", "tool", "event"]
    assert entries[0]["parts"][0]["text"] == "python train.py"
    assert (entries[1]["name"], entries[1]["outcome"], entries[1]["duration_ms"]) == ("bash", "ok", 60_000)
    assert entries[1]["parts"][0]["text"] == "loss 0.3"
    assert entries[2]["text"] == "已完成"
    running = (await client.get("/api/sandbox/jobs/running/transcript")).json()
    assert running["live"] is True
    assert [e["kind"] for e in running["entries"]] == ["user"]
    assert (await client.get("/api/sandbox/jobs/nope/transcript")).status_code == 404


async def test_archived_agent_jobs_can_still_be_read(client: httpx.AsyncClient) -> None:
    recorded = _ended("recorded", "failed", ago=30, kind="agent", error="模型请求失败")
    unrecorded = _ended("unrecorded", "succeeded", ago=40, kind="agent")
    events = [JobEvent(at=time.time() - 35, text="开始工作")]
    for finished in (recorded, unrecorded):
        await archive.archive_job(finished, events)
    said = [
        {"kind": k, "parts": [{"type": "text", "text": t}]} for k, t in (("user", "搭个网站"), ("assistant", "好的"))
    ]
    async with get_session() as s:
        s.add(Transcript(job_id="recorded", source="omp", content="full", entries=said))
    body = (await client.get("/api/sandbox/jobs/recorded/transcript")).json()
    assert (body["available"], body["source"]) == (True, "omp")
    assert [e["kind"] for e in body["entries"]] == ["user", "assistant", "event"]
    assert body["entries"][-1] == {**body["entries"][-1], "level": "error", "text": "失败：模型请求失败"}
    # A job from before transcripts shows its task and its event log.
    old = (await client.get("/api/sandbox/jobs/unrecorded/transcript")).json()
    assert old["available"] is False
    assert [(e["kind"], e.get("text")) for e in old["entries"]] == [
        ("user", None),
        ("event", "开始工作"),
        ("event", "已完成"),
    ]
