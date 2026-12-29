"""Record a pydantic-ai run and turn it into transcript entries.

:class:`TranscriptRecorder` is a capability added to every agent whose run the console shows (chat, tldr, report,
ops). Each model request carries the whole history so far (``request_context.messages``, instructions included),
so keeping the latest one plus its response gives the complete conversation even when the run fails or is
cancelled later. What a request carried besides (settings, tool definitions) is kept per request. Tool executions
are timed per call id; that also covers tools that finished after the last model request (their results never went
back to the model). ``on_change`` is called at every step (a request sent or answered, an answer growing, a tool
started or ended), so the transcript can be written while the run goes.
"""

import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pydantic_core
from pydantic_ai import ModelRetry, ToolReturn
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import ToolRetryError
from pydantic_ai.messages import (
    BinaryContent,
    FilePart,
    ImageUrl,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryFeedbackPart,
    RetryPromptPart,  # pyright: ignore[reportDeprecated]
    SystemPromptPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.messages import TextPart as AiTextPart
from pydantic_ai.messages import ThinkingPart as AiThinkingPart
from pydantic_ai.messages import ToolCallPart as AiToolCallPart

from yggdrasil.domain.transcript.notes import TraceNotes
from yggdrasil.domain.transcript.schema import (
    Entry,
    ImagePart,
    Outcome,
    Part,
    SubCall,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolSpec,
    Usage,
)
from yggdrasil.llm.errors import FALLBACK_ERRORS, describe
from yggdrasil.llm.streaming import IN_FLIGHT, InFlight

MAX_TEXT = 200_000  # characters kept per text part; tool results are capped far below this by the tools themselves


@dataclass(slots=True)
class ToolRecord:
    name: str
    started: float
    ended: float | None = None
    outcome: Outcome = "ok"
    result: Any = None


@dataclass(slots=True)
class Sent:
    """What one model request carried besides its messages and instructions."""

    at: float
    settings: dict[str, Any]
    output_mode: str
    tools: list[ToolSpec]
    fallbacks: list[str] = field(default_factory=list)  # what the route's earlier models failed with


@dataclass
class TranscriptRecorder(AbstractCapability[Any]):
    history: list[ModelMessage] = field(default_factory=list)
    spans: list[tuple[float, float]] = field(default_factory=list)  # (start, end) of each answered model request
    requests: list[Sent] = field(default_factory=list)  # one per model request sent, answered or not
    tools: dict[str, ToolRecord] = field(default_factory=dict)
    failure: tuple[float, str] | None = None  # (when, error) of a model request that raised
    # A run that continues an earlier answer's conversation: that conversation (sent as message history, shown by
    # the earlier invocation's transcript, so left out of this one) and the earlier invocation's id.
    prior: list[ModelMessage] = field(default_factory=list)
    continued_from: str | None = None
    # What the pipeline did with the model's answer instead of sending it as written: (when, what).
    remarks: list[tuple[float, str]] = field(default_factory=list)
    cuts: dict[int, str] = field(default_factory=dict)  # why an answer was ended early, by its place in ``spans``
    writing: InFlight | None = None  # the model request being answered right now
    noting: list[str] = field(default_factory=list)  # what the route's earlier models fail with during it
    unfinished: ModelResponse | None = None  # what the model had written when its last request was cut off
    on_change: Callable[[], None] | None = None

    def _changed(self) -> None:
        if self.on_change is not None:
            self.on_change()

    async def wrap_model_request(self, ctx: Any, *, request_context: Any, handler: Any) -> ModelResponse:
        self.history = list(request_context.messages)
        started = time.time()
        sent = _sent(started, request_context)
        self.requests.append(sent)
        self._changed()
        watch = self.writing = InFlight(self._changed)
        noted = self.noting = []
        self.unfinished = None
        answered = False
        try:
            response = await handler(request_context)
            answered = True
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self.failure = (time.time(), describe(e)[:2000])
            self._changed()
            raise
        finally:
            self.writing = None
            sent.fallbacks = list(noted)
            if not answered and watch.response is not None:
                self.unfinished = watch.response.get()
        if watch.cut:
            self.cuts[len(self.spans)] = watch.cut
        self.spans.append((started, time.time()))
        self.history.append(response)
        self._changed()
        return response

    async def before_model_request(self, ctx: Any, request_context: Any) -> Any:
        # For the model classes under the request (FallbackModel, MeteredModel). Set here and not around the handler
        # above: a streamed request is opened by the task that reads the stream, and only what this hook sets is
        # carried over to it. Nothing resets them there, so they hold this request's own objects, which the
        # recorder lets go of when the request ends.
        FALLBACK_ERRORS.set(self.noting)
        IN_FLIGHT.set(self.writing)
        return request_context

    async def wrap_tool_execute(self, ctx: Any, *, call: Any, tool_def: Any, args: Any, handler: Any) -> Any:
        record = self.tools[call.tool_call_id] = ToolRecord(call.tool_name, time.time())
        self._changed()
        try:
            result = await handler(args)
        except BaseException as e:
            record.ended = time.time()
            if isinstance(e, asyncio.CancelledError):
                record.outcome = "cancelled"  # no result text: the error repr is just task internals
            elif isinstance(e, ModelRetry | ToolRetryError):
                record.outcome, record.result = "retry", str(e)
            else:
                record.outcome, record.result = "error", f"{type(e).__name__}: {e}"
            self._changed()
            raise
        record.ended = time.time()
        record.result = result
        self._changed()
        return result


def _at(epoch: float | None) -> datetime | None:
    return datetime.fromtimestamp(epoch, UTC) if epoch else None


def _ms(start: float | None, end: float | None) -> int | None:
    return int((end - start) * 1000) if start and end else None


def text_part(text: str, full: bool) -> TextPart:
    return TextPart(text=text[:MAX_TEXT] if full else None, chars=len(text))


def _content(content: Any, notes: TraceNotes, full: bool) -> list[Part]:
    """User-side content: strings, images, other attachments."""
    items = content if isinstance(content, list) else [content]
    parts: list[Part] = []
    for item in items:
        if isinstance(item, str):
            if item:
                parts.append(text_part(item, full))
        elif isinstance(item, BinaryContent):
            if item.is_image:
                parts.append(
                    ImagePart(blob=notes.image(item.data, item.media_type), mime=item.media_type, bytes=len(item.data))
                )
            else:
                parts.append(text_part(f"[附件 {item.media_type}，{len(item.data)} 字节]", full))
        elif isinstance(item, ImageUrl):
            parts.append(ImagePart(url=item.url if full else None, mime=item.media_type or ""))
        else:
            parts.append(text_part(str(item), full))
    return parts


def _result_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    return_value = getattr(result, "return_value", result)  # ToolReturn
    if isinstance(return_value, str):
        return return_value
    try:
        return json.dumps(return_value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(return_value)


def _args(part: AiToolCallPart, partial: bool) -> dict[str, Any]:
    """A tool call's arguments; of a call still being written, what can be read of them so far."""
    if not partial or not isinstance(part.args, str):
        return part.args_as_dict()
    try:
        args = pydantic_core.from_json(part.args, allow_partial="trailing-strings")
    except ValueError:
        return {}
    return args if isinstance(args, dict) else {}


def _response(
    msg: ModelResponse, span: tuple[float, float] | None, notes: TraceNotes, full: bool, *, partial: bool = False
) -> Entry:
    """A model's answer; ``partial``: as far as a request that is still streaming has come."""
    parts: list[Part] = []
    for part in msg.parts:
        if isinstance(part, AiTextPart):
            if part.content:
                parts.append(text_part(part.content, full))
        elif isinstance(part, AiThinkingPart):
            redacted = not part.content and bool(part.signature)
            parts.append(
                ThinkingPart(text=part.content[:MAX_TEXT] if full else None, chars=len(part.content), redacted=redacted)
            )
        elif isinstance(part, AiToolCallPart):
            args = _args(part, partial)
            parts.append(
                ToolCallPart(
                    id=part.tool_call_id,
                    name=part.tool_name,
                    args=args if full else None,
                    chars=len(part.args_as_json_str()),
                )
            )
        elif isinstance(part, FilePart) and isinstance(part.content, BinaryContent):
            data = part.content
            image = ImagePart(blob=notes.image(data.data, data.media_type), mime=data.media_type, bytes=len(data.data))
            parts.append(image)
        else:  # built-in (provider-side) tool parts and anything newer
            parts.append(text_part(f"[{part.part_kind}]", full))
    usage = msg.usage
    return Entry(
        kind="assistant",
        at=_at(span[1]) if span else msg.timestamp,
        parts=parts,
        model=msg.model_name,
        duration_ms=_ms(*span) if span else None,
        # Of an answer still being written the provider has not said yet what it cost.
        usage=None
        if partial
        else Usage(
            input=usage.input_tokens,
            output=usage.output_tokens,
            cached=usage.cache_read_tokens,
            cache_write=usage.cache_write_tokens,
        ),
        finish=msg.finish_reason,
        partial=partial or None,
    )


UNFINISHED = "没写完"  # ``finish`` of an answer whose request was cut off (cancelled, failed) while it was written


def _so_far(recorder: TranscriptRecorder, notes: TraceNotes, *, live: bool) -> Entry | None:
    """The answer of the request that has not ended, as far as it came: being written right now (``live`` only), or
    left behind by a request that was cut off. None: nothing of it."""
    stream = recorder.writing.response if live and recorder.writing else None
    answer = stream.get() if stream is not None else recorder.unfinished
    if answer is None or not answer.parts:
        return None
    entry = _response(answer, None, notes, notes.full, partial=True)
    if stream is None:
        entry.partial, entry.finish = None, UNFINISHED
    return entry


def _tool_entry(
    call_id: str, name: str, text: str | None, record: ToolRecord | None, notes: TraceNotes, at: datetime | None
) -> Entry:
    outcome: Outcome = record.outcome if record else "ok"
    if call_id in notes.errors and outcome == "ok":
        outcome = "error"
    parts: list[Part] = [text_part(text, notes.full)] if text is not None else []
    return Entry(
        kind="tool",
        at=_at(record.ended) if record and record.ended else at,
        call_id=call_id,
        name=name,
        parts=parts,
        outcome=outcome,
        duration_ms=_ms(record.started, record.ended) if record else None,
        display=notes.displays.get(call_id),
        bridge=notes.bridge.get(call_id),
        calls=_subs(notes, call_id),
    )


def _subs(notes: TraceNotes, call_id: str) -> list[SubCall] | None:
    """The model calls made on the side by tool call ``call_id`` ("": by the pipeline), each as its conversation."""
    made = notes.subs.get(call_id)
    if not made:
        return None
    return [
        SubCall(name=name, entries=_conversation(recorder, notes, live=False, top=False)) for name, _, recorder in made
    ]


def take_side_calls(notes: TraceNotes, call_id: str) -> list[SubCall] | None:
    """The model calls made on the side under ``call_id``, taken out of ``notes``: for a caller that writes its own
    record of that call (the tool bridge) instead of leaving it to :func:`entries`."""
    calls = _subs(notes, call_id)
    notes.subs.pop(call_id, None)
    return calls


def entries(recorder: TranscriptRecorder, notes: TraceNotes, *, live: bool = False) -> list[Entry]:
    """The run's conversation; images referenced by the entries are added to ``notes.blobs``. ``live``: the run is
    still going, so a tool without a result is running, not cancelled, and gets no entry yet."""
    out = _conversation(recorder, notes, live=live, top=True)
    # Those the pipeline made itself, after the conversation they followed.
    for (name, when, _), call in zip(notes.subs.get("", []), _subs(notes, "") or [], strict=True):
        out.append(Entry(kind="event", at=_at(when), level="info", text=f"另外调用了模型：{name}", calls=[call]))
    out += [Entry(kind="event", at=_at(when), level="info", text=text) for when, text in recorder.remarks]
    return out


def _conversation(recorder: TranscriptRecorder, notes: TraceNotes, *, live: bool, top: bool) -> list[Entry]:
    """What ``recorder`` saw as entries. ``top``: it is the run's own conversation, whose first user turn shows the
    QQ context; a model call on the side has none."""
    full = notes.full
    out: list[Entry] = []
    system: str | None = None
    responses = 0
    shown: Sent | None = None  # the last request an entry was written for
    returned: set[str] = set()
    first_user = top
    # Message history comes back as copies (merged with the new request), so its parts are found by value.
    prior = [p for m in recorder.prior for p in m.parts]
    if recorder.continued_from:
        text = f"接着调用 {recorder.continued_from} 的对话继续；之前的 {len(recorder.prior)} 条消息见那次调用"
        out.append(Entry(kind="event", level="info", text=text))
    for msg in recorder.history:
        parts = [p for p in msg.parts if p not in prior] if prior else list(msg.parts)
        if not parts:
            continue
        if isinstance(msg, ModelResponse):
            span = recorder.spans[responses] if responses < len(recorder.spans) else None
            if responses < len(recorder.requests):
                request = recorder.requests[responses]
                out += _request_entries(request, shown, answered=True)
                shown = request
            responses += 1
            out.append(_response(msg, span, notes, full))
            if why := recorder.cuts.get(responses - 1):
                out.append(Entry(kind="event", at=_at(span[1]) if span else None, level="warn", text=why))
            continue
        assert isinstance(msg, ModelRequest)
        if msg.instructions and msg.instructions != system:
            system = msg.instructions
            out.append(Entry(kind="system", at=msg.timestamp, parts=[text_part(system, full)]))
        # A ToolReturn's extra content (the image view_image hands over) comes back to the model as user content at
        # the end of the request; it is shown on the tool entry that produced it instead.
        extra_content = any(
            isinstance(part, ToolReturnPart)
            and isinstance(rec := recorder.tools.get(part.tool_call_id), ToolRecord)
            and isinstance(rec.result, ToolReturn)
            and rec.result.content
            for part in msg.parts
        )
        for part in parts:
            if isinstance(part, SystemPromptPart):
                out.append(Entry(kind="system", at=part.timestamp, parts=[text_part(part.content, full)]))
            elif isinstance(part, UserPromptPart):
                if extra_content:
                    continue
                display = notes.context if first_user and full else None  # chat content: full mode only
                out.append(
                    Entry(kind="user", at=part.timestamp, parts=_content(part.content, notes, full), display=display)
                )
                first_user = False
            elif isinstance(part, ToolReturnPart):
                returned.add(part.tool_call_id)
                record = recorder.tools.get(part.tool_call_id)
                text = part.model_response_str()
                entry = _tool_entry(part.tool_call_id, part.tool_name, text, record, notes, part.timestamp)
                if part.outcome == "retried":
                    entry.outcome = "retry"
                if record and isinstance(record.result, ToolReturn) and record.result.content:
                    entry.parts += _content(record.result.content, notes, full)
                out.append(entry)
            elif isinstance(part, RetryFeedbackPart):
                out.append(
                    Entry(
                        kind="event",
                        at=part.timestamp,
                        level="warn",
                        text="输出不合格，要求模型重写",
                        parts=[text_part(part.model_response(), full)],
                    )
                )
            elif isinstance(part, RetryPromptPart):  # pyright: ignore[reportDeprecated]
                text = part.model_response()
                if part.tool_name:
                    returned.add(part.tool_call_id)
                    entry = _tool_entry(
                        part.tool_call_id,
                        part.tool_name,
                        text,
                        recorder.tools.get(part.tool_call_id),
                        notes,
                        part.timestamp,
                    )
                    entry.outcome = "retry"
                    out.append(entry)
                else:
                    out.append(
                        Entry(
                            kind="event",
                            at=part.timestamp,
                            level="warn",
                            text="输出不合格，要求模型重写",
                            parts=[text_part(text, full)],
                        )
                    )
    # Tools that ran after the last model request (the run failed or was cancelled before reporting back).
    for call_id, record in recorder.tools.items():
        if call_id in returned:
            continue
        text = _result_text(record.result) if record.result is not None else None
        entry = _tool_entry(call_id, record.name, text, record, notes, None)
        if record.ended is None:
            if live:
                continue
            entry.outcome = "cancelled"
        out.append(entry)
    if len(recorder.requests) > responses:  # sent and not answered: still waiting, or it failed
        out += _request_entries(recorder.requests[-1], shown, answered=False)
        if (so_far := _so_far(recorder, notes, live=live)) is not None:
            out.append(so_far)
    if recorder.failure:
        when, error = recorder.failure
        text = f"模型请求失败：{error}" if full else "模型请求失败"
        out.append(Entry(kind="event", at=_at(when), level="error", text=text))
    return out


def _sent(at: float, request_context: Any) -> Sent:
    """The settings and the tool definitions in the model's sight of a request about to go out, as the agent hands
    them to the model class. A tool of a skill that is not loaded yet goes out with the request but stays hidden
    from the model (``defer_loading``) until history reveals it: it is left out here."""
    params = request_context.model_request_parameters

    def spec(tool: Any, *, output: bool) -> ToolSpec:
        return ToolSpec(
            name=tool.name,
            description=tool.description or "",
            parameters=tool.parameters_json_schema,
            output=output,
        )

    seen = [t for t in params.function_tools if not t.defer_loading or t.name in params.revealed_tool_names]
    tools = [spec(t, output=False) for t in seen] + [spec(t, output=True) for t in params.output_tools]
    settings = json.loads(json.dumps(dict(request_context.model_settings or {}), default=str))
    return Sent(at, settings, str(params.output_mode), tools)


def _request_entries(request: Sent, before: Sent | None, *, answered: bool) -> list[Entry]:
    """The ``request`` entry of a model request, holding what differs from the request ``before`` (none when nothing
    does), then what the route's earlier models failed with when a later one ``answered``."""
    known = {tool.name: tool for tool in before.tools} if before else {}
    names = {tool.name for tool in request.tools}
    tools = [tool for tool in request.tools if known.get(tool.name) != tool]
    dropped = [name for name in known if name not in names]
    settings = request.settings if before is None or before.settings != request.settings else None
    output_mode = request.output_mode if before is None or before.output_mode != request.output_mode else None
    out: list[Entry] = []
    if tools or dropped or settings is not None or output_mode is not None:
        out.append(
            Entry(
                kind="request",
                at=_at(request.at),
                tools=tools,
                dropped=dropped,
                tool_count=len(request.tools),
                settings=settings,
                output_mode=output_mode,
            )
        )
    if answered:
        out += [
            Entry(kind="event", at=_at(request.at), level="warn", text=f"路由里靠前的模型没答上，换下一个：{error}")
            for error in request.fallbacks
        ]
    return out
