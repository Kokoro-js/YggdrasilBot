from pydantic_ai import Agent
from pydantic_ai.messages import ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import UsageLimits

from tests.support.run import Script, answer, resolved_model
from yggdrasil.core.schema import BotReply
from yggdrasil.runs.agent.budget import SPENT, ToolBudget, budget_for


def _reads(n: int) -> list[ToolCallPart]:
    return [ToolCallPart("read_url", {"url": "https://example.com"}) for _ in range(n)]


async def _run(budget: ToolBudget, script: Script) -> int:
    """How many pages a run of ``script`` within ``budget`` read; its last turn has to be an answer."""
    agent = Agent(FunctionModel(script), output_type=BotReply, capabilities=[budget])
    reads = 0

    @agent.tool_plain
    async def read_url(url: str) -> str:  # pyright: ignore[reportUnusedParameter]
        nonlocal reads
        reads += 1
        return "正文"

    await agent.run("问题", usage_limits=UsageLimits(request_limit=budget.requests))
    return reads


async def test_a_parallel_batch_past_the_budget_runs_only_the_calls_within_it() -> None:
    script = Script(_reads(2), _reads(2), answer())
    assert await _run(ToolBudget(requests=12, tool_calls=3), script) == 3
    assert [script.returned(1), script.returned(2)] == [["正文", "正文"], ["正文", SPENT]]


async def test_a_model_that_keeps_calling_still_answers_in_the_last_request() -> None:
    script = Script(_reads(2), _reads(2), _reads(2), answer())
    assert await _run(ToolBudget(requests=4, tool_calls=3), script) == 3
    assert script.returned(3) == [SPENT, SPENT]
    assert [list(tools) for tools in script.tools] == [["read_url"]] * 3 + [[]]


async def test_calls_feeding_the_last_request_are_not_run_although_calls_are_left() -> None:
    script = Script(_reads(1), _reads(1), answer())
    assert await _run(ToolBudget(requests=3, tool_calls=16), script) == 1
    assert [script.returned(1), script.returned(2)] == [["正文"], [SPENT]]
    assert [list(tools) for tools in script.tools] == [["read_url"], ["read_url"], []]


async def test_each_run_gets_a_fresh_count() -> None:
    budget = ToolBudget(requests=12, tool_calls=3)
    for _ in range(2):
        assert await _run(budget, Script(_reads(2), _reads(2), answer())) == 3


def test_the_limits_of_a_route_stand_in_for_the_defaults() -> None:
    limits = {"request_limit": 25, "tool_calls_limit": 0, "total_tokens_limit": 90000}
    bare, limited = (resolved_model(Script(), limits=route) for route in ({}, limits))
    assert budget_for(bare, requests=12, tool_calls=16) == ToolBudget(requests=12, tool_calls=16)
    assert budget_for(limited, requests=12, tool_calls=16) == ToolBudget(requests=25, tool_calls=0)
    assert bare.usage_limits(12) == UsageLimits(request_limit=12)
    assert limited.usage_limits(12) == UsageLimits(request_limit=25, total_tokens_limit=90000)
