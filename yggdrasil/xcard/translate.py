"""The model's part: every text of the card in Chinese, or why a post is not for the group."""

import secrets
from collections.abc import Mapping

from pydantic import BaseModel, Field
from pydantic_ai import Agent, BinaryContent, ModelRetry
from pydantic_ai.messages import UserContent

from yggdrasil.agent.deps import Deps
from yggdrasil.execution.runner import RunExecutor, RunSpec
from yggdrasil.llm.errors import refusal
from yggdrasil.llm.registry import ResolvedModel
from yggdrasil.prompts import render
from yggdrasil.tools import x
from yggdrasil.xcard.content import Content, Entry


class Translation(BaseModel):
    n: int = Field(description="段落编号")
    text: str = Field(description="中文译文；原文已经是中文或没有要翻译的文字时留空")


class Refused(BaseModel):
    post: int = Field(description="帖子编号")
    reason: str = Field(description="不翻译的原因，十几个字，不复述内容")


class CardTranslation(BaseModel):
    translations: list[Translation] = Field(default_factory=list)
    refused: list[Refused] = Field(default_factory=list)


def _prompt(content: Content, pictures: Mapping[int, list[bytes]], nonce: str) -> list[UserContent]:
    """The numbered posts and their numbered texts, then ``pictures`` (by post number): all that the card shows, since
    the model judges them too."""
    blocks, n = [], 0
    for number, entry in enumerate(content.entries(), 1):
        lines = []
        for part in entry.parts:
            n += 1
            lines.append(f"[{n}] {part.text}")
        body = "\n".join(lines).replace(nonce, "") or "（没有文字）"
        author = x.who(entry.post).replace(nonce, "")
        blocks.append(f"<帖子-{nonce}>\n帖子 {number}，作者 {author}\n{body}\n</帖子-{nonce}>")
    prompt: list[UserContent] = ["\n\n".join(blocks)]
    for number, shown in pictures.items():
        for picture in shown:
            prompt += [f"帖子 {number} 的图：", BinaryContent(picture, media_type="image/jpeg")]
    return prompt


def _unanswered(content: Content, answer: CardTranslation) -> list[int]:
    given = {t.n for t in answer.translations}
    refused = {r.post for r in answer.refused}
    entries = content.entries()
    # A refused post hides the one it quotes, which comes right after it.
    refused |= {n + 1 for n, entry in enumerate(entries, 1) if n in refused and entry.quote is not None}
    missing, n = [], 0
    for number, entry in enumerate(entries, 1):
        for _ in entry.parts:
            n += 1
            if number not in refused and n not in given:
                missing.append(n)
    return missing


def _apply(content: Content, answer: CardTranslation) -> None:
    entries = content.entries()
    parts = [part for entry in entries for part in entry.parts]
    for t in answer.translations:
        if 0 < t.n <= len(parts):
            parts[t.n - 1].translation = t.text.strip()
    for r in answer.refused:
        if 0 < r.post <= len(entries):
            _withhold(entries[r.post - 1], f"模型拒绝翻译：{r.reason.strip() or '没有说明原因'}")


def _withhold(entry: Entry, why: str) -> None:
    entry.withheld = why
    if entry.quote is not None:  # it is shown inside the post
        entry.quote.withheld = why


async def translate(
    executor: RunExecutor,
    model: ResolvedModel,
    deps: Deps,
    content: Content,
    pictures: Mapping[int, list[bytes]],
) -> str | None:
    """Fill in ``content``: translations, and what the model or the provider's classifier refused. Returns the status
    of a run that ended here (recorded already), else None."""
    nonce = secrets.token_hex(3)
    agent = Agent(
        model.model,
        output_type=CardTranslation,
        deps_type=Deps,
        instructions=render("xcard_translate", tag=f"帖子-{nonce}"),
        capabilities=[executor.recorder],
        name="xcard",
        retries=2,
    )

    async def _complete(answer: CardTranslation) -> CardTranslation:
        if missing := _unanswered(content, answer):
            raise ModelRetry(f"漏了段落 {'、'.join(map(str, missing))}：每段都要给一条，不用翻译的 text 留空")
        return answer

    agent.output_validator(_complete)
    spec = RunSpec(
        agent=agent,
        prompt=_prompt(content, pictures, nonce),
        deps=deps,
        model=model,
        limits=model.limits,
        filter_text=deps.request_text,
    )
    try:
        outcome = await executor.execute(spec)
    except Exception as e:
        if (told := refusal(e)) is None:
            raise
        why = "被模型服务商的安全分类器拦截" + (f"（{told.category}）" if told.category else "")
        for entry in content.entries():
            entry.withheld = why
        return None
    if outcome.result is None:
        return outcome.status
    _apply(content, outcome.result.output)
    return None
