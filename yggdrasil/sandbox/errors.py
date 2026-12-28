"""Sandbox error types.

How they reach the model: harness ``FileSystem`` tools (``ws_read_file`` / ``ws_edit_file``) turn a
``WorkspaceError`` (other than ``WorkspaceUnavailableError``) raised by the file operation into ``ToolFailed`` with
the exception text, which the model reads as a failed tool call and the run continues. One raised earlier, while the
tool resolves the working directory (the first file operation attaches the workspace), passes through the harness;
so does any other exception. Those the run's ``agent.tools.base.ToolFailures`` turns into text. So every failure
the model should read and work around (limits, a workspace that cannot be created right now) is a
``SandboxToolError``: a ``WorkspaceError`` for the harness tools and a ``SandboxError`` for the bot's own sandbox
tools, shown to the model with its message alone. ``WorkspaceUnavailableError`` stays for an environment that is
really gone mid-run: a harness tool passes it on, and the model reads it as a failed call like the rest.
"""

from pydantic_ai.workspaces import WorkspaceError


class SandboxError(Exception):
    """User/model-facing sandbox failure; the message is Chinese and safe to show."""


class SandboxNotConfigured(SandboxError):
    """The sandbox is not configured (token unset) or disabled."""


class SandboxToolError(SandboxError, WorkspaceError):
    """A failure the model sees as a failed tool call: per-invocation limits, acquisition failures."""
