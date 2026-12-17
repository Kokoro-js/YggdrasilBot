"""Images the bot sends. The images it makes (``render_*``, ``generate_image``, the workspace's ``show()``) only become
``img#N`` handles; a reply sends the handles its sections name (``Section.images``: checked by
:func:`check_reply_images`, resolved and moderated by :func:`reply_images` before delivery). A finished job's
pictures are attached directly (:func:`attach_image`)."""

import asyncio
import io
from collections import Counter
from dataclasses import replace
from typing import Annotated, Any, Literal

from PIL import Image
from pydantic import Field
from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.tools import ToolDefinition

from yggdrasil.agent.deps import Deps
from yggdrasil.agent.tools.base import chat_tool, resolve_ref
from yggdrasil.config import APP_CONFIG
from yggdrasil.core.log import LOGGER
from yggdrasil.llm.images import ImageError, ImageOptions, ImageVariant, OutputFormat
from yggdrasil.llm.registry import generate_images
from yggdrasil.media import IMAGE_MAX_DOWNLOAD, compact_image, fit_image, load_image, media_bytes, media_type
from yggdrasil.moderation.image import ImageVerdict, check_image
from yggdrasil.runtime import snapshot
from yggdrasil.schema import BotReply
from yggdrasil.settings import Settings
from yggdrasil.tools import render as renderer
from yggdrasil.tools.errors import ToolError
from yggdrasil.transcript.notes import blob_id

MAX_IMAGES = 4  # pictures per reply: the ones its sections embed plus a job report's attached ones


def _verify_image(blob: bytes) -> None:
    try:
        with Image.open(io.BytesIO(blob)) as img:
            img.verify()
    except (OSError, ValueError, Image.DecompressionBombError) as e:
        raise ToolError("这个文件不是能发的图片（支持 PNG、JPEG、GIF、WebP 等）") from e


def _for_moderation(blob: bytes) -> bytes:
    _verify_image(blob)
    with Image.open(io.BytesIO(blob)) as img:
        if img.format in ("GIF", "WEBP") and getattr(img, "is_animated", False):
            return blob  # Outbound animation stays intact; moderation builds its own frame sheet.
    return fit_image(blob)


def needs_image_check(settings: Settings) -> bool:
    """Images the bot sends (embedded in a reply, attached to a job report, generated) follow the group's output
    moderation switch."""
    return settings.moderation.enabled and settings.moderation.check_output


async def screen_image(deps: Deps, blob: bytes, *, check: Any = None, call_id: str | None = None) -> bytes:
    """An image the bot is about to send: checked to be a picture, and moderated when the group moderates output
    (the moderation model gets it fitted to a vision model's limits). Returned as it came:
    :func:`~yggdrasil.agent.media.compact_image` prepares what goes out. The moderation call goes into the run's
    record, on tool call ``call_id`` when a tool asked for it."""
    if not needs_image_check(deps.settings):
        await asyncio.to_thread(_verify_image, blob)
        return blob
    verdict: ImageVerdict = await (check or check_image)(await asyncio.to_thread(_for_moderation, blob))
    if verdict.record is not None:
        deps.notes.sub(call_id, "image_moderation", verdict.record)
    if verdict.model:
        deps.vision_tokens.append((verdict.model, verdict.input_tokens, verdict.output_tokens))
    if not verdict.safe:
        reason = "审核没通过" if verdict.category != "error" else "审核出错"
        raise ToolError(f"这张图{reason}（{verdict.category}），不能发；不要在正文里描述它的内容")
    return blob


async def attach_image(deps: Deps, blob: bytes, caption: str, *, check: Any = check_image) -> None:
    """Moderate (when the group moderates output) and attach one picture after the reply's sections, whatever the
    reply references: a finished job's pictures."""
    picture = await asyncio.to_thread(compact_image, await screen_image(deps, blob, check=check), ours=True)
    deps.images.append((picture, caption.strip()))


def _made(deps: Deps, image: bytes, caption: str, by: Literal["render", "generate", "show"]) -> str:
    """Register an image the bot made (``by`` a render_* tool, generate_image or the workspace's ``show()``) as an
    ``img#N`` handle; it goes out only if a section of the reply names it."""
    sha = blob_id(image)
    deps.made_images[sha] = image
    key = deps.handles.add("image", {"blob": sha, "caption": caption, "made": by})
    assert key is not None  # images always get a handle
    return key


def _made_text(keys: list[str], caption: str) -> str:
    refs = "、".join(keys)
    what = f"共 {len(keys)} 页，{caption or '无标题'}" if len(keys) > 1 else caption or "无标题"
    return f"已生成 {refs}（{what}）。要发就在回复某一节的 images 里写 {refs}；不引用就不会发。"


async def show_image(deps: Deps, blob: bytes, caption: str, *, call_id: str | None = None) -> str:
    """The workspace's ``show()``: check that ``blob`` is a picture and register it as an ``img#N`` handle."""
    await asyncio.to_thread(_verify_image, blob)
    caption = caption.strip()
    key = _made(deps, blob, caption, "show")
    deps.notes.shown(call_id, [(blob, caption)], mime=media_type(blob))
    return _made_text([key], caption)


async def _render(ctx: RunContext[Deps], kind: renderer.Kind, source: str, caption: str) -> str:
    if not APP_CONFIG.render_url:
        raise ToolError("没有配置渲染服务")
    cfg = ctx.deps.settings.tools
    wanted = cfg.render_markdown_max_pages if kind == "markdown" else 1
    pngs, warnings = await renderer.render(
        kind,
        source,
        base_url=APP_CONFIG.render_url,
        max_images=wanted,
        max_source_chars=cfg.render_max_source_chars,
        timeout_s=float(cfg.render_timeout_s),
    )
    caption = caption.strip()
    pages = [
        (png, caption if i == 1 else (f"{caption}（{i}/{len(pngs)}）" if caption else ""))
        for i, png in enumerate(pngs[:wanted], 1)
    ]
    keys = [_made(ctx.deps, png, page, "render") for png, page in pages]
    ctx.deps.notes.shown(ctx.tool_call_id, pages)
    result = _made_text(keys, caption)
    if warnings:
        lines = "\n".join(f"- {w}" for w in warnings)
        result += f"\n渲染时有问题（图已经生成，需要的话改好内容后重新生成，只引用新的那张）：\n{lines}"
    return result


@chat_tool("render_mermaid")
async def render_mermaid(ctx: RunContext[Deps], code: str, caption: str = "") -> str:
    """把 Mermaid 代码渲染成图片，返回 img#N 句柄；要发就在回复某一节的 images 里写它，不引用就不会发。只用于本来
    就该是图表的内容（流程、时序、状态、结构关系），不要拿它给真实的网页、界面、产品画示意图。支持所有
    Mermaid 图类型：flowchart、sequenceDiagram、classDiagram、stateDiagram、erDiagram、gantt、mindmap、timeline、
    pie、sankey、xychart 等。节点文字用中文即可，含特殊字符的文字用双引号包起来。语法错误会返回报错和出错的行，
    改好后重试。"""
    return await _render(ctx, "mermaid", code, caption)


@chat_tool("render_markdown")
async def render_markdown(ctx: RunContext[Deps], markdown: str, caption: str = "") -> str:
    """把 Markdown 按 GitHub 风格排版渲染成图片，返回 img#N 句柄（每页一个）；要发就在回复某一节的 images 里写它，
    不引用就不会发。支持 GFM 表格、代码高亮、数学公式 $…$ / $$…$$、提示块 > [!NOTE]、任务列表、脚注，```mermaid
    代码块会直接画成图。内容长会自动分成多页，最多 4 页（一条回复总共最多发 4 张图）；放不下会报错，删减后重试。
    适合对比表、代码、带格式的长内容这类纯文本消息里不好看的东西。"""
    return await _render(ctx, "markdown", markdown, caption)


@chat_tool("render_html")
async def render_html(ctx: RunContext[Deps], html: str, caption: str = "") -> str:
    """把一段 HTML 渲染成一张图片，返回 img#N 句柄；要发就在回复某一节的 images 里写它，不引用就不会发。
    只能用内联 style，不能用脚本，也不能引用外部图片、字体或链接。Markdown 表达不了的排版（卡片、色块、复杂表格）
    再用它。"""
    return await _render(ctx, "html", html, caption)


def check_reply_images(ctx: RunContext[Deps], reply: BotReply) -> BotReply:
    """Output validator of the chat / tldr agents: ``Section.images`` may only name image handles of this
    conversation, each once, and no more than the reply has room for next to any attached pictures."""
    if reply.mode not in ("forward", "plain"):
        return reply
    deps = ctx.deps
    sections = [s.model_copy(update={"images": [k.strip() for k in s.images]}) for s in reply.sections]
    keys = [k for s in sections for k in s.images]
    for key in keys:
        h = deps.handles.get(key)
        if h is None:
            raise ModelRetry(
                f"images 里的「{key}」不是这次对话里的句柄：只能写工具结果或聊天记录里出现过的 img#N，"
                "没有要发的图就留空"
            )
        if h.kind != "image":
            raise ModelRetry(f"images 里的 {key} 不是图片：只能写 img#N")
    if twice := [k for k, n in Counter(keys).items() if n > 1]:
        raise ModelRetry(f"{'、'.join(twice)} 在 images 里写了不止一次：每张图只放一次")
    room = MAX_IMAGES - len(deps.images)
    if len(keys) > room:
        attached = f"，任务的 {len(deps.images)} 张图已经附上了" if deps.images else ""
        raise ModelRetry(
            f"一条回复最多发 {MAX_IMAGES} 张图{attached}；images 里写了 {len(keys)} 张，这次最多放 {room} 张，"
            "只留最要紧的"
        )
    return reply.model_copy(update={"sections": sections})


async def reply_images(deps: Deps, reply: BotReply) -> dict[str, tuple[bytes, str]]:
    """(image, caption) of each handle ``reply``'s sections name, ready to send: images this run made from
    ``Deps.made_images``, earlier ones from the blob store, the rest downloaded. Rendered pages are not
    image-moderated and drawn ones were when they were made; every other picture is checked and moderated like any
    image the bot sends. All go out through :func:`~yggdrasil.agent.media.compact_image`. One that fails is left out
    (and logged); the reply still goes."""
    keys = list(dict.fromkeys(k.strip() for s in reply.sections for k in s.images))
    if reply.mode not in ("forward", "plain") or not keys:
        return {}
    results = await asyncio.gather(*(_reply_image(deps, key) for key in keys), return_exceptions=True)
    pictures: dict[str, tuple[bytes, str]] = {}
    for key, result in zip(keys, results, strict=True):
        if isinstance(result, Exception):
            LOGGER.warning("reply image {} left out: {!r}", key, result)
        elif isinstance(result, BaseException):
            raise result
        else:
            pictures[key] = result
    return pictures


async def _reply_image(deps: Deps, key: str) -> tuple[bytes, str]:
    h = deps.handles.get(key)
    if h is None or h.kind != "image":
        raise ToolError(f"{key} 不是图片句柄")
    blob, _ = await media_bytes(deps.qq, deps.group_id, deps.user_id, h, IMAGE_MAX_DOWNLOAD, made=deps.made_images)
    made = h.data.get("made")
    if made not in ("render", "generate"):
        blob = await screen_image(deps, blob)
    image = await asyncio.to_thread(compact_image, blob, ours=bool(made))
    return image, str(h.data.get("caption") or "") if made else ""


MAX_REFERENCES = 4
MAX_DRAWN = 8  # pictures generate_image draws per run, its calls from workspace code included: each one is paid for
type AspectRatio = Literal["auto", "1:1", "3:2", "2:3", "4:3", "3:4", "16:9", "9:16", "21:9"]


async def prepare_generate_image(_ctx: RunContext[Deps], definition: ToolDefinition) -> ToolDefinition:
    snap = snapshot()
    available = []
    for variant, task in (("fast", "image"), ("precise", "image_precise")):
        route = snap.routes.get(task)
        provider = snap.providers.get(route.provider_id) if route else None
        available.append(
            f"{variant}={route.model}" if route and provider and provider.enabled else f"{variant} 未配置或已停用"
        )
    note = "当前画图路由：" + "；".join(available) + "。按已配置路由选择；用户指定的档位不可用时说明情况。"
    return replace(definition, description=f"{definition.description or ''}\n{note}")


@chat_tool("generate_image")
async def generate_image(
    ctx: RunContext[Deps],
    prompt: str,
    references: list[str] | None = None,
    aspect_ratio: AspectRatio = "auto",
    caption: str = "",
    variant: ImageVariant = "fast",
    output_format: OutputFormat | None = None,
    frame_count: Annotated[int, Field(ge=2, le=16)] | None = None,
    frame_duration_ms: Annotated[int, Field(ge=20, le=2000)] | None = None,
) -> str:
    """画图：凭空生成一张想象出来的图，或参照群里的图改图，返回 img#N 句柄；要发就在回复某一节的 images 里写它（只发图
    时选 mode=plain，正文可以留空或写一句话），不引用就不会发。真实存在的网页、界面、产品长什么样不要用它生成，那要
    用工作区的浏览器截图。
    prompt 写清画面内容、风格、构图和图里要出现的文字；用户说得简单时按他的意思补全细节，不要改变意图。
    references 是参考图（最多 4 张）：img#N 句柄、图片格式的 file#N，或聊天记录里的消息编号 #N（有多张时 #N/2 取第 2
    张）；“把这张图改成……”时传被引用的那张，刚画的 img#N 也能接着改。aspect_ratio 是画幅，用户没要求就用 auto。
    caption 是图的标题，可以留空。
    variant: fast 用快速画图路由，precise 用精细路由；用户明确指定快/精细时优先遵从。精细路由已配置时，
    密集文字、复杂排版、需要精确保留细节的改图选 precise；仅配置 fast 时普通请求用 fast，
    用户明确要求 precise 而不可用时说明情况不自行降档。用户要求动图、动画或循环 GIF 时 output_format="gif"，
    在 prompt 描述动作与循环；frame_count（2–16）和 frame_duration_ms（20–2000）只用于 GIF。
    生成要几十秒，按张计费，一次请求最多画 8 张；重画后只引用要发的那张。"""
    deps = ctx.deps
    max_refs = deps.settings.tools.generate_image_max_references
    if len(references or []) > max_refs:
        raise ToolError(f"参考图最多 {max_refs} 张")
    if len(deps.drawn) >= MAX_DRAWN:
        raise ToolError(f"这次请求已经画了 {MAX_DRAWN} 张，不能再画了；从画好的里面选要发的")
    slot = ctx.tool_call_id or ""
    deps.drawn.append(slot)  # before the call: calls running side by side count too
    try:
        refs: list[tuple[bytes, str]] = []
        for ref in references or []:
            h = await resolve_ref(ctx, ref, "image", "file")
            img = await load_image(deps.qq, deps.group_id, deps.user_id, h, made=deps.made_images)
            deps.notes.image(img.data, img.content.media_type, segment=h.data)
            refs.append((img.data, img.content.media_type))
        try:
            result = await generate_images(
                prompt,
                references=refs,
                aspect_ratio=None if aspect_ratio == "auto" else aspect_ratio,
                variant=variant,
                options=ImageOptions(
                    output_format=output_format, frame_count=frame_count, frame_duration_ms=frame_duration_ms
                ),
            )
        except ImageError as e:
            raise ToolError(f"画图失败：{e}") from e
    except BaseException:
        deps.drawn.remove(slot)  # nothing was drawn
        raise
    deps.vision_tokens.append((result.model, result.input_tokens, result.output_tokens))
    # Moderated here, not when the reply goes out: the model must learn now that it has no picture to send.
    pictures = [
        await asyncio.to_thread(compact_image, await screen_image(deps, data, call_id=ctx.tool_call_id), ours=True)
        for data, _ in result.images
    ]
    caption = caption.strip()
    keys = [_made(deps, picture, caption, "generate") for picture in pictures]
    for picture in pictures:
        deps.notes.shown(ctx.tool_call_id, [(picture, caption)], mime=media_type(picture))
    cost = f"这次花费 ${result.cost:.3f}。" if result.cost is not None else ""
    return _made_text(keys, caption) + cost
