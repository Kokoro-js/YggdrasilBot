"""Short persona-voiced notices from the quick_ack model (currently: the pending-review notice)."""

from yggdrasil.core.prompts import render
from yggdrasil.core.settings import Settings
from yggdrasil.domain.transcript.notes import TraceNotes
from yggdrasil.domain.transcript.side import side_call
from yggdrasil.llm.registry import chat_model


async def review_notice(request: str, settings: Settings, notes: TraceNotes) -> str:
    """One sentence telling the asker to wait for an admin; the call goes into the run's record (``notes``)."""
    prompt = render("review_notice", persona=settings.persona, request=request[:800])
    result = await side_call(chat_model("quick_ack"), "review_notice", prompt, notes, None)
    return result.output.strip()[:60]
