"""What becomes of a finished answer (sent, held for review, refused, swallowed by QQ), and the run that reports a
background job."""

from typing import Any, Literal

import pytest

from tests.support.groups import fresh_group
from tests.support.jobs import job
from tests.support.qq import FakeQQ, incoming
from tests.support.run import CHAT, Script, answer, quiet_ports, without_database
from yggdrasil.execution.record import Meta
from yggdrasil.moderation.guard import Verdict
from yggdrasil.pipeline import invoke, reply, report
from yggdrasil.qq.model import Dropped, Login
from yggdrasil.settings import Settings

GROUP, SELF, ALICE = fresh_group(), 10001, 20001


class Records:
    """What a run recorded: its reactions, how its row ended and what was billed."""

    def __init__(self) -> None:
        self.reactions: list[str] = []
        self.finished: list[tuple[str, Any]] = []
        self.meta = Meta()
        self.billed: list[int] = []

    def ports(self, script: Script, **ports: Any) -> Any:
        async def react(_qq: Any, _group_id: Any, _message_id: Any, emoji: str) -> None:
            self.reactions.append(emoji)

        async def finish_row(_id: Any, status: str, _error: Any, meta: Meta, _ack: Any, **extra: Any) -> None:
            self.finished.append((status, extra.get("reply_qq_message_id")))
            self.meta = meta

        async def add_tokens(_group_id: Any, tokens: int) -> None:
            self.billed.append(tokens)

        return quiet_ports(script, **{"react": react, "finish_row": finish_row, "add_tokens": add_tokens, **ports})


def _judged(action: Literal["review", "drop"]) -> Any:
    async def moderate(stage: str, *_a: Any, **_k: Any) -> Verdict:
        if stage == "input":
            return Verdict(stage, "Safe", 0.0)
        return Verdict(stage, "Unsafe", 0.9, ["违法"], action=action)

    return moderate


@pytest.mark.parametrize(
    ("action", "send", "status"),
    [("review", None, "review"), ("drop", None, "rejected"), (None, Dropped("filtered"), "dropped")],
)
async def test_an_answer_that_does_not_go_out_is_recorded_as_what_stopped_it(
    monkeypatch: pytest.MonkeyPatch, action: Any, send: Exception | None, status: str
) -> None:
    without_database(monkeypatch)
    reviews: list[dict[str, Any]] = []

    async def create_review(_qq: Any, **fields: Any) -> None:
        reviews.append(fields)

    monkeypatch.setattr(reply, "create_review", create_review)
    qq = FakeQQ({"login": Login(SELF, "Yggdrasil"), **({"send_forward": send} if send else {})}, self_id=SELF)
    m = incoming("问个问题", group_id=GROUP, user_id=ALICE, self_id=SELF, message_id=7, to_me=True)
    settings = Settings.model_validate({"moderation": {"notify_group_on_review": False}})
    seen = Records()
    ports = seen.ports(Script(answer()), **({"moderate": _judged(action)} if action else {}))

    assert await invoke.Invocator(qq, m, CHAT, "chat", "", settings, GROUP, ports=ports).run() == status

    cfg = settings.interaction
    assert seen.finished == [(status, None)]
    assert seen.reactions == [cfg.received_emoji, cfg.review_emoji]
    assert [r["trigger_qq_message_id"] for r in reviews] == ([7] if status == "review" else [])
    if send is None:
        assert qq.called("send_forward") == []


async def test_a_job_report_quotes_the_request_first_and_bills_what_the_job_spent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def member_label(*_: Any) -> str:
        return "阿丽"

    monkeypatch.setattr(report, "member_label", member_label)
    finished = job(
        GROUP,
        kind="agent",
        user_id=ALICE,
        trigger_message_id=7,
        status="succeeded",
        result="页面在 /workspace/site",
        model="claude-a",
        usage={"input_tokens": 1000, "output_tokens": 200, "cached_tokens": 50},
    )
    qq = FakeQQ({"login": Login(SELF, "Yggdrasil"), "send": 40}, self_id=SELF)
    seen, script = Records(), Script(answer(text="做好了"))
    settings = Settings.model_validate({"moderation": {"enabled": False}})
    assert await report.ReportInvocator(qq, finished, settings, ports=seen.ports(script)).run() == "ok"

    assert "页面在 /workspace/site" in script.prompts[0]
    assert [name for name, _ in qq.calls if name.startswith("send")] == ["send", "send_forward"]
    quote, headline = qq.called("send")[0]["segments"][0], qq.called("send")[0]["segments"][-1]
    assert (quote["type"], quote["data"]["message_id"]) == ("reply", 7)
    assert "后台任务「网页」" in headline["data"]["text"]
    assert [status for status, _ in seen.finished] == ["ok"]
    assert "relay/claude-a" in seen.meta.models
    own = seen.meta.tokens_in + seen.meta.tokens_out - 1200
    assert own > 0
    assert seen.billed == [1200 + own]
