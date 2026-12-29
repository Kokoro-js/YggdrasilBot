"""What the bot asks models to do. Each task is routed to a model of its own in the console."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Task:
    label: str  # its name in the console
    # Capabilities a route's models must have; checked on save when the catalog knows the model.
    # Agents with tools or structured output (pydantic-ai output tools) need tool calling.
    needs: tuple[str, ...] = ()


TASKS: dict[str, Task] = {
    "chat": Task("对话", ("tools",)),
    "tldr": Task("TL;DR", ("tools",)),
    # Translates the posts of link cards (``xgg <link>``).
    "translate": Task("链接卡片翻译", ("vision", "tools")),
    "quick_ack": Task("快速响应"),
    "ops": Task("管理操作", ("tools",)),
    "vision": Task("看图", ("vision",)),
    # Describes, tags and moderates collected stickers (yggdrasil.domain.stickers.tagging).
    "sticker": Task("表情包打标", ("vision", "tools")),
    "moderation": Task("风险打分审核"),
    "embedding": Task("向量"),
    # Vectors of pictures and texts in one space (yggdrasil.domain.gallery): a multimodal model on an OpenAI-style
    # /embeddings that takes image_url items, such as wemm-embedding-2b.
    "image_embedding": Task("图片向量"),
    "rerank": Task("重排"),
    "memory_topic": Task("话题分段", ("tools",)),
    "memory_glossary": Task("黑话词典", ("tools",)),
    "memory_profile": Task("用户画像", ("tools",)),
    "memory_digest": Task("每日摘要", ("tools",)),
    # Image generation (yggdrasil.llm.images): OpenRouter /images, OpenAI /images/generations + /edits,
    # and Gemini native :generateContent.
    "image": Task("画图（快速 / 默认）", ("image_output",)),
    "image_precise": Task("画图（精细）", ("image_output",)),
    # Picks a sticker to drop into the chat (domain.stickers.drop): a decision model such as Jev on OpenRouter's
    # Decisions API or Gemini Decision on Google's, not a chat model.
    "sticker_pick": Task("挑表情包"),
}
