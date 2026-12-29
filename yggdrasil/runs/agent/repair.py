"""Repair of an answer a model wrote as text, before pydantic-ai parses it."""

from dataclasses import dataclass
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.capabilities.abstract import RawOutput
from pydantic_ai.output import OutputContext

from yggdrasil.core.log import LOGGER
from yggdrasil.core.schema import reply_json


@dataclass
class ReplyRepair(AbstractCapability[Any]):
    """Drops what the model wrote before the JSON object of its answer (``schema.reply_json``), so the answer is
    taken as it is instead of being sent back for a rewrite, which costs a whole request. An answer without any
    JSON object still goes back."""

    async def before_output_validate(
        self, ctx: RunContext[Any], *, output_context: OutputContext, output: RawOutput
    ) -> RawOutput:
        if not isinstance(output, str) or output_context.tool_call is not None:
            return output
        repaired = reply_json(output)
        if len(repaired) != len(output) and not ctx.partial_output:
            LOGGER.info("reply: dropped {} characters before the JSON", len(output) - len(repaired))
        return repaired
