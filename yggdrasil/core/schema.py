"""Shared pure data contracts across layers (zero internal yggdrasil imports)."""

from typing import Any, Literal

from pydantic import BaseModel, Field

# First line of the metadata node appended to merged-forward replies (also skipped when expanding forwards).
META_TITLE = "⚙ 元数据"

# On a route of the admin API (``openapi_extra=NEEDS_CONFIRM``): hard to take back, or costly. The API itself runs it
# as asked; a caller acting for someone (the ops agent, ``ops.panel``) holds the call until that person confirmed it.
NEEDS_CONFIRM: dict[str, Any] = {"x-confirm": True}


class ModelCaps(BaseModel):
    # models.dev "provider/model"; UPSTREAM_PREFIX or MANUAL_PREFIX (yggdrasil.llm.catalog) + the provider's model id
    catalog_id: str
    vision: bool
    pdf: bool
    tools: bool
    reasoning: bool
    context: int | None = None
    output: int | None = None
    image_output: bool = False  # generates images (the `image` task)


class Hit(BaseModel):
    title: str = ""
    url: str = ""
    snippet: str = ""


class Section(BaseModel):
    # No title: the forward card preview shows the first lines of each node, so a heading wastes it.
    content: str = Field(
        description="正文，纯文本，不要 markdown，不要加小标题；按意思分段，段落之间空一行。不要写消息编号（#123456）和"
        "句柄（img#1 这类）：群友看不到它们，提到某条消息、某张图就说是谁什么时候发的什么"
    )
    images: list[str] = Field(
        default_factory=list,
        description="这一节要发的图片句柄（img#N），按顺序，图紧跟在这一节正文后面：写在讲到它的那一节。render_*、"
        "show() 生成的图和聊天、网页里的图都行；整条回复最多 4 张，没写进来的图不会发",
    )


class SourceRef(BaseModel):
    label: str = Field(
        description="来源名称，如网页标题、文件名；群里的消息、图片、转发写成“谁、什么时候发的什么”"
        "（如“小明 12-06 发的截图”），不要写消息编号和句柄"
    )
    url: str | None = Field(default=None, description="来源的网址，没有就不写")


# mode=plain: a short answer as one ordinary group message (chat only).
PLAIN_MAX_CHARS = 120
PLAIN_MAX_IMAGES = 2


class BotReply(BaseModel):
    """The structured answer of the chat / tldr agents."""

    # plain's limits are given here, not only in the chat instructions: a chat request that replies to a tldr answer
    # runs on the tldr instructions, and this description is all it learns about plain.
    mode: Literal["forward", "plain", "silent", "done"] = Field(
        description="forward：合并转发；"
        f"plain：一条普通消息，一两句话（正文不超过 {PLAIN_MAX_CHARS} 字）或 1–{PLAIN_MAX_IMAGES} 张图"
        "（只在普通答疑里可用）；silent：不回复；done：已经用操作类工具完成了请求（比如撤回），不再发消息"
    )
    title: str | None = Field(default=None, description="mode=forward 时这次回复的主题（≤20 字）")
    sections: list[Section] = Field(default_factory=list, description="mode=forward / plain 时的各节（plain 只写一节）")
    sources: list[SourceRef] = Field(default_factory=list, description="引用过的来源")
    silent_reason: str | None = Field(
        default=None, description="mode=silent 时一句话说明为什么不回（只记日志，不发出去）"
    )

    def full_text(self) -> str:
        return "\n\n".join(s.content for s in self.sections if s.content.strip())

    def plain_excess(self) -> str | None:
        """What makes this reply too big for one ordinary message (mode=plain), or None."""
        size = len(self.full_text().strip())
        if size > PLAIN_MAX_CHARS:
            return f"正文 {size} 字，超过 {PLAIN_MAX_CHARS} 字"
        pictures = sum(len(s.images) for s in self.sections)
        if pictures > PLAIN_MAX_IMAGES:
            return f"图有 {pictures} 张，超过 {PLAIN_MAX_IMAGES} 张"
        return None


def reply_json(text: str) -> str:
    """A text answer from its first ``{`` on: what a model wrote before the JSON object is not part of the answer.
    ``claude-opus-5-5`` often starts with a stray character or a few unrelated words (2026-12). Fenced JSON is left
    alone: pydantic-ai takes it out of the fences itself."""
    at = text.find("{")
    return text if at <= 0 or "```" in text else text[at:]


def reply_format() -> str:
    """What a model that answers in text is told to write as its ``BotReply``: the JSON shape on one line, then the
    notes of the fields. It stands in for pydantic-ai's prompted-output text, the JSON schema with its Chinese
    escaped, which costs more than twice the tokens."""
    reply, section, source = BotReply.model_fields, Section.model_fields, SourceRef.model_fields
    shape = (
        '{"mode": "forward" | "plain" | "silent" | "done", "title": "…", '
        '"sections": [{"content": "…", "images": ["img#1"]}], '
        '"sources": [{"label": "…", "url": "…"}], "silent_reason": "…"}'
    )
    notes = {
        "mode（必填）": reply["mode"],
        "title": reply["title"],
        "sections": reply["sections"],
        "sections[].content": section["content"],
        "sections[].images": section["images"],
        "sources": reply["sources"],
        "sources[].label": source["label"],
        "sources[].url": source["url"],
        "silent_reason": reply["silent_reason"],
    }
    return "\n".join(
        [
            "## 回复的写法",
            "整条回复只能是一个 JSON 对象：不要放进代码块，前后也不要写别的字。用不到的字段不写。",
            shape,
            *(f"- {name}：{field.description}" for name, field in notes.items()),
        ]
    )


class OpsReply(BaseModel):
    """The structured answer of the ops agent."""

    mode: Literal["done", "reply"] = Field(
        description="done：已用工具完成操作，不发消息；reply：回一段简短纯文本（查询结果、失败原因、需要澄清时）"
    )
    text: str | None = Field(default=None, description="mode=reply 时发出的文字，纯文本，简短")
