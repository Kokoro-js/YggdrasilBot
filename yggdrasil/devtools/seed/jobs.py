"""Background sandbox jobs: archived ones and a report run, and one still running in Redis."""

import sys
from datetime import timedelta
from typing import Any

from yggdrasil.core.kv import redis_client
from yggdrasil.devtools.seed.chat import Chat
from yggdrasil.devtools.seed.data import ADMIN, JOB_PREFIX, NOW, TECH
from yggdrasil.devtools.seed.replay import invoke
from yggdrasil.devtools.seed.scenarios import SAFE, Run, Turn, bot_reply
from yggdrasil.domain.jobs import archive
from yggdrasil.domain.jobs.model import ACTIVE_KEY, Job, JobEvent, events_key, group_key, running_key
from yggdrasil.sandbox.state import job_key


def _job(suffix: str, title: str, script: str, *, hours: float, minutes: float, **kw: Any) -> Job:
    created = (NOW - timedelta(hours=hours)).timestamp()
    ended = created + minutes * 60 if kw.get("status", "succeeded") not in ("running", "starting") else None
    defaults: dict[str, Any] = {
        "group_id": TECH,
        "user_id": 20003,
        "trigger_message_id": None,
        "invocation_id": None,
        "request_text": title,
        "workspace": "train",
        "claim": f"ygg-sbx-{TECH}-seed",
        "deadline": created + 3600,
        "ended_at": ended,
        "status": "succeeded",
    }
    return Job(id=f"{JOB_PREFIX}{suffix}", title=title, spec=script, created_at=created, **(defaults | kw))


async def add_jobs(chats: dict[int, Chat]) -> None:
    train = _job(
        "train",
        "训练小模型",
        "python train.py --epochs 3",
        hours=5,
        minutes=12,
        exit_code=0,
        result="epoch 1 loss 0.82\nepoch 2 loss 0.51\nepoch 3 loss 0.33\n模型已保存到 /workspace/runs/model.pt",
        report="done",
    )
    crawl = _job(
        "crawl",
        "抓取更新日志",
        "python crawl.py https://example.com/changelog",
        hours=4,
        minutes=1,
        status="failed",
        exit_code=1,
        error="退出码 1",
        result='Traceback (most recent call last):\n  File "crawl.py", line 12\nConnectionError: example.com refused',
        report="done",
    )
    convert = _job(
        "convert",
        "转码视频",
        "ffmpeg -i in/raw.mov -c:v libx264 out.mp4",
        hours=2,
        minutes=3,
        status="cancelled",
        cancel=f"admin:{ADMIN}",
        error="已按要求取消",
        report="done",
    )
    report = Run(
        "report",
        "report",
        "ok",
        [
            Turn(
                output=bot_reply(
                    "模型训练好了",
                    "三轮训练跑完了，loss 从 0.82 降到 0.33；模型在工作区 train 的 /workspace/runs/model.pt。",
                )
            )
        ],
        user_id=train.user_id,
        prompt=f"后台任务「{train.title}」已完成。\n任务：{train.spec}\n结果：{train.result}\n请向发起人简短汇报。",
        output_verdict=SAFE,
    )
    train.report_invocation = str(await invoke(report, chats, report_job=train))

    def events(job: Job, *texts: str) -> list[JobEvent]:
        end = job.ended_at or NOW.timestamp()
        step = (end - job.created_at) / max(1, len(texts))
        return [JobEvent(at=job.created_at + i * step, text=t) for i, t in enumerate(texts)]

    for job, log in (
        (train, events(train, "已启动", "已完成")),
        (crawl, events(crawl, "已启动", "失败")),
        (convert, events(convert, "已启动", "请求取消（admin）", "已取消")),
    ):
        await archive.archive_job(job, log)

    live = _job(
        "live",
        "下载数据集",
        "python download.py --all",
        hours=0.1,
        minutes=0,
        status="running",
        user_id=20001,
        deadline=(NOW + timedelta(minutes=20)).timestamp(),
    )
    try:
        r = redis_client()
        await r.hset(job_key(live.id), mapping=live.to_hash())  # pyright: ignore[reportArgumentType, reportGeneralTypeIssues]
        await r.hset(running_key(live.group_id), live.id, "1")  # pyright: ignore[reportGeneralTypeIssues]
        await r.zadd(group_key(live.group_id), {live.id: live.created_at})
        await r.sadd(ACTIVE_KEY, live.id)  # pyright: ignore[reportGeneralTypeIssues]
        for e in events(live, "已启动"):
            await r.lpush(events_key(live.id), f"{e.at!r}\t{e.text}")  # pyright: ignore[reportGeneralTypeIssues]
    except Exception as e:  # the rest of the seed is still useful without Redis
        sys.stderr.write(f"redis unavailable, skipped the running job: {e}\n")
