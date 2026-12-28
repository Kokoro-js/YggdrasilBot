"""What every pydantic-ai tool of a run gets as ``ctx.deps``."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any

from yggdrasil.agent.permissions import Role
from yggdrasil.media.handles import Handle, Handles
from yggdrasil.qq.client import QQ
from yggdrasil.settings import Settings
from yggdrasil.transcript.notes import TraceNotes

if TYPE_CHECKING:
    from yggdrasil.agent.bridge import RunBridge
    from yggdrasil.sandbox import Session

__all__ = ["Deps", "Handle", "Handles", "OpsState", "QuotedMessage"]


@dataclass(slots=True)
class QuotedMessage:
    """The message quoted by the triggering message, as the management tools see it."""

    qq_message_id: int
    is_self: bool
    text: str  # mentions as 名字(QQ), attachments as handles


@dataclass
class OpsState:
    """Management-tool state attached to an ops run or a superuser's chat run (built up front before the agent)."""

    quoted: QuotedMessage | None = None
    # What was waiting for this superuser's confirmation when the run began, if the request confirms.
    held: str | None = None
    ask_first: bool = False  # chat runs: every write waits for explicit 确认
    waiting: list[dict[str, Any]] = field(default_factory=list)  # calls this run put on hold


@dataclass
class Deps:
    qq: QQ
    group_id: int | None
    user_id: int
    settings: Settings
    handles: Handles
    task: str  # route serving this run (chat / tldr / ops); decides whether view_image hands over the raw image
    # QQ id of the replied-to bot message the speaker may recall (None: no recall tool this run)
    recall_target: int | None = None
    answer_message_id: int | None = None  # QQ id of the bot message this request replies to, whoever may recall it
    self_id: int = 0  # the bot's QQ id; only used to render its own messages/mentions as {bot_name}(你)
    actions: list[str] = field(default_factory=list)  # side effects done by action tools, for mode=done
    tool_counts: Counter[str] = field(default_factory=Counter)
    tool_seconds: defaultdict[str, float] = field(default_factory=lambda: defaultdict(float))  # wall time per tool
    vision_tokens: list[tuple[str, int, int]] = field(default_factory=list)  # (model, in, out) of sub-calls
    images: list[tuple[bytes, str]] = field(default_factory=list)
    sandbox: "Session | None" = None  # this run's workspace session (chat with the sandbox suite only)
    # How to work in the workspace (pipeline.prompt.workspace_rules): the first open_workspace hands it over, then "".
    workspace_rules: str = ""
    # Where this run came from, for background jobs whose report replies to the trigger message later.
    trigger_message_id: int | None = None
    invocation_id: str | None = None
    request_text: str = ""
    quoted_text: str = ""  # the message this request replies to, when a member wrote it
    notes: TraceNotes = field(default_factory=TraceNotes)  # what tools showed the model, for the transcript
    made_images: dict[str, bytes] = field(default_factory=dict)
    drawn: list[str] = field(default_factory=list)
    # Tool results must be text (calls through the tool bridge): view_image and scanned read_file pages are described
    # by the vision model instead of handed over as images.
    text_only: bool = False
    bridge: "RunBridge | None" = None  # the run's tool bridge token, issued by its first sh / py call (agent.bridge)
    ops: OpsState | None = None  # management-tool state (ops runs and superuser chat runs)
    speaker_role: Role = "member"  # requester's role (member / admin / owner / superuser)
    chat_since: datetime | None = None  # recent_chat shows nothing older (agent.background)

    @property
    def actor(self) -> str:
        return f"qq:{self.user_id}"
