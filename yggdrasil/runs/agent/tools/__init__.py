"""Agent tools; failures are returned as text so the model can adapt.

Everything in ``ALL_TOOLS`` is read-only, and workspace code may call it too (``agent.bridge``). Action tools
(``action_tools``) change things; chat and tldr runs have them. ``recall_message`` acts only when the code has already
decided the speaker may (``Deps.recall_target``); ``record_feedback`` (``agent/tools/feedback.py``) only writes down
what the model heard. The sandbox workspace suite lives in ``agent/tools/sandbox.py`` (its job tools in
``agent/tools/jobs.py``). This module never imports them, and the suite's gate ``suite_enabled`` sits here, next to
the handler policy it reads, so they need nothing from it.
"""

from collections.abc import Awaitable, Callable

from pydantic_ai import RunContext, Tool

from yggdrasil.core.errors import ToolError
from yggdrasil.core.settings import Settings
from yggdrasil.runs.agent.deps import Deps
from yggdrasil.runs.agent.tools import attachments, feedback, history, images, web
from yggdrasil.runs.agent.tools.base import ToolResult, chat_tool

ALL_TOOLS: dict[str, Callable[..., Awaitable[ToolResult]]] = {
    "web_search": web.web_search,
    "read_url": web.read_url,
    "read_x": web.read_x,
    "search_x": web.search_x,
    "search_history": history.search_history,
    "get_messages_around": history.get_messages_around,
    "recent_chat": history.recent_chat,
    "search_images": history.search_images,
    "lookup_glossary": history.lookup_glossary,
    "get_profile": history.get_profile,
    "expand_forward": attachments.expand_forward,
    "read_file": attachments.read_file,
    "view_image": attachments.view_image,
    "check_provenance": attachments.check_provenance,
    "render_mermaid": images.render_mermaid,
    "render_markdown": images.render_markdown,
    "render_html": images.render_html,
    "generate_image": images.generate_image,
}


# chat gets recent chat injected into the prompt; tldr summarizes the target itself, so it fetches chat
# context only on demand and gets no profiles (they slant the summary toward the asker). The sandbox
# suite (pseudo tool name SANDBOX, see agent/tools/sandbox.py) is chat only.
SANDBOX = "sandbox"
_HANDLER_EXCLUDED: dict[str, frozenset[str]] = {
    "chat": frozenset({"recent_chat"}),
    "tldr": frozenset({"get_profile", "generate_image", "check_provenance", SANDBOX}),
    "followup": frozenset({"generate_image", "check_provenance", SANDBOX}),
}


def _sandbox_requested(enabled: list[str], handler: str) -> bool:
    """Whether this handler's settings ask for the sandbox suite (deployment gates are checked separately)."""
    return SANDBOX in enabled and SANDBOX not in _HANDLER_EXCLUDED.get(handler, frozenset())


def suite_enabled(
    settings: Settings, handler: str, group_id: int | None, *, global_settings: Settings, configured: bool
) -> bool:
    """Whether this run gets the sandbox suite: group chat runs only, when the group's ``tools.enabled``
    names ``sandbox``, the global kill switch is on and the deployment has a sandbox configured."""
    return (
        group_id is not None
        and _sandbox_requested(settings.tools.enabled, handler)
        and global_settings.tools.sandbox_enabled
        and configured
    )


def tool_names(enabled: list[str], handler: str) -> list[str]:
    excluded = _HANDLER_EXCLUDED.get(handler, frozenset())
    return [name for name in enabled if name in ALL_TOOLS and name not in excluded]


_PREPARE = {
    "generate_image": images.prepare_generate_image,
    "web_search": web.prepare_web_search,
}


def tools_for(names: list[str]) -> list[Tool[Deps]]:
    return [Tool(ALL_TOOLS[name], takes_ctx=True, prepare=_PREPARE.get(name)) for name in names]


@chat_tool("recall_message")
async def recall_message(ctx: RunContext[Deps]) -> str:
    """撤回被回复的那条消息（你自己发的）。成功后选 mode=done，不要再发消息；失败就照实说明。"""
    target = ctx.deps.recall_target
    if target is None:
        raise ToolError("这次没有可以撤回的消息：请求者没有回复你的消息，或者没有权限让你撤回")
    await ctx.deps.qq.recall(group_id=ctx.deps.group_id, user_id=ctx.deps.user_id, message_id=target)
    ctx.deps.actions.append(f"recall {target}")
    return "已撤回"


def action_tools(settings: Settings) -> list[Tool[Deps]]:
    """The action tools: ``record_feedback`` where ``tools.feedback`` is on. Settings alone decide them, so a reply
    that continues an answer sends the tools that answer had (``pipeline.session``) unless they changed in between;
    whether this run may act is ``Deps``' business."""
    tools = [Tool(recall_message, takes_ctx=True)]
    if settings.tools.feedback:
        tools.append(Tool(feedback.record_feedback, takes_ctx=True))
    return tools
