"""What a failed model run is recorded and shown as."""

from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from pydantic_ai.exceptions import ContentFilterError, ModelAPIError, UnexpectedModelBehavior
from pydantic_ai.messages import ModelMessagesTypeAdapter, ModelResponse

from yggdrasil.core.log import LOGGER
from yggdrasil.core.metrics import LLM_FALLBACKS

# What a provider says about an answer it cut off (Anthropic's stop_details, Google's block reason).
_DETAIL_KEYS = ("refusal_category", "refusal", "block_reason")
_SUB_CHARS = 400


class UpstreamError(Exception):
    """A direct provider HTTP call (images, decisions) failed or refused."""


@dataclass(frozen=True, slots=True)
class Refusal:
    """The provider's content filter stopped the answer."""

    category: str | None  # the provider's label, e.g. Anthropic's "cyber"
    explanation: str | None  # the provider's own sentence about it


def _response_details(exc: UnexpectedModelBehavior) -> dict[str, Any] | None:
    """``provider_details`` of the response pydantic-ai attached as the error's body. That body is a dump of the whole
    response, thinking signatures first and the reason last, so cut to any length it shows everything but the reason.
    None when the body is something else."""
    try:
        messages = ModelMessagesTypeAdapter.validate_json(exc.body or "")
    except ValueError:
        return None
    last = messages[-1] if messages else None
    return (last.provider_details or {}) if isinstance(last, ModelResponse) else None


def refusal(exc: BaseException) -> Refusal | None:
    if not isinstance(exc, ContentFilterError):
        return None
    details = _response_details(exc) or {}
    category, explanation = details.get("refusal_category"), details.get("refusal")
    return Refusal(str(category) if category else None, str(explanation) if explanation else None)


def describe(exc: BaseException) -> str:
    """An exception as the text an invocation records: the reason first, so a caller's length cut keeps it. A group
    (every model of a fallback route failed) lists what each one failed with; its own message only counts them."""
    name = type(exc).__name__
    if isinstance(exc, BaseExceptionGroup):
        subs = "".join(f"\n- {describe(sub)[:_SUB_CHARS]}" for sub in exc.exceptions)
        return f"{name}: {exc.message}{subs}"
    if isinstance(exc, UnexpectedModelBehavior) and (details := _response_details(exc)) is not None:
        lines = "".join(f"\n{key}: {details[key]}" for key in _DETAIL_KEYS if details.get(key))
        return f"{name}: {exc.message}{lines}"
    return f"{name}: {exc}"


# What the earlier models of a route failed with during the model request being recorded (None: nobody records).
# ``FallbackModel`` moves on to the next model without a word, so an answer from the fallback model looked like the
# route's first choice having answered.
FALLBACK_ERRORS: ContextVar[list[str] | None] = ContextVar("fallback_errors", default=None)


def note_fallback(exc: Exception) -> bool:
    """``fallback_on`` of a route's ``FallbackModel``: the next model on an API error, as by default, with the error
    noted for the record, logged, and counted in metrics (M25)."""
    if not isinstance(exc, ModelAPIError):
        return False
    summary = describe(exc)[:_SUB_CHARS]
    LOGGER.warning("llm fallback triggered after {}: {}", type(exc).__name__, summary)
    LLM_FALLBACKS.add(1, {"error": type(exc).__name__})
    if (noted := FALLBACK_ERRORS.get()) is not None:
        noted.append(summary)
    return True
