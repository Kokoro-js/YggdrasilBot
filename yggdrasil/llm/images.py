"""Image generation transports and model-specific request sizing.

Business callers supply a prompt, references and a ratio. OpenAI, OpenRouter and
Gemini native (``generateContent``) wire formats, multipart encoding and response decoding live here.
"""

import base64
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, Field, model_validator

from yggdrasil.core.config import APP_CONFIG
from yggdrasil.core.runtime import ProviderInfo
from yggdrasil.llm.errors import UpstreamError
from yggdrasil.llm.protocols import gemini_root, resolve_image_api

type ImageVariant = Literal["fast", "precise"]
type OutputFormat = Literal["png", "jpeg", "webp", "gif"]


class ImageOptions(BaseModel):
    output_format: OutputFormat | None = None
    frame_count: int | None = Field(default=None, ge=2, le=16)
    frame_duration_ms: int | None = Field(default=None, ge=20, le=2000)

    @model_validator(mode="after")
    def animation_requires_gif(self) -> "ImageOptions":
        if self.output_format != "gif" and (self.frame_count is not None or self.frame_duration_ms is not None):
            raise ValueError("frame_count 和 frame_duration_ms 只能用于 GIF")
        return self


class ImageError(UpstreamError):
    """The image API refused or failed; the message is the provider's own explanation."""


@dataclass(frozen=True, slots=True)
class GeneratedImages:
    images: list[tuple[bytes, str]]  # (bytes, media type)
    model: str  # route label, provider/model
    input_tokens: int
    output_tokens: int
    cost: float | None  # USD, when the provider reports it


_IMAGE_FORMATS = {
    "png": "image/png",
    "jpeg": "image/jpeg",
    "jpg": "image/jpeg",
    "webp": "image/webp",
    "gif": "image/gif",
}
_WIDE_ASPECTS = frozenset({"3:2", "4:3", "16:9", "21:9"})
_TALL_ASPECTS = frozenset({"2:3", "3:4", "9:16"})


def _openai_size(model: str, aspect_ratio: str) -> str:
    """OpenAI takes pixel sizes; GPT Image 2.x supports exact aspect ratios in multiples of 16."""
    bare = model.rsplit("/", 1)[-1].lower()
    if bare.startswith("gpt-image-2") or bare == "chatgpt-image-latest":
        sizes = {
            "1:1": "1024x1024",
            "3:2": "1536x1024",
            "2:3": "1024x1536",
            "4:3": "1536x1152",
            "3:4": "1152x1536",
            "16:9": "1536x864",
            "9:16": "864x1536",
            "21:9": "1792x768",
        }
        if aspect_ratio not in sizes:
            raise ImageError(f"不支持的图片比例：{aspect_ratio}")
        return sizes[aspect_ratio]
    if bare.startswith("dall-e-3"):
        if aspect_ratio in _WIDE_ASPECTS:
            return "1792x1024"
        if aspect_ratio in _TALL_ASPECTS:
            return "1024x1792"
        return "1024x1024"
    if bare.startswith("dall-e-2"):
        return "1024x1024"
    # GPT Image 1.x and unknown gateway aliases use the standard OpenAI sizes.
    if aspect_ratio in _WIDE_ASPECTS:
        return "1536x1024"
    if aspect_ratio in _TALL_ASPECTS:
        return "1024x1536"
    return "1024x1024"


def _form_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (dict, list)):
        import json

        return json.dumps(v, ensure_ascii=False)
    return str(v)


async def _post_image_request(
    client: httpx.AsyncClient | None,
    url: str,
    *,
    headers: dict[str, str],
    json_body: dict[str, Any] | None = None,
    form_data: dict[str, str] | None = None,
    files: list[tuple[str, tuple[str, bytes, str]]] | None = None,
) -> httpx.Response:
    async def _send(c: httpx.AsyncClient) -> httpx.Response:
        if files is not None:
            return await c.post(url, data=form_data, files=files, headers=headers)
        return await c.post(url, json=json_body, headers=headers)

    if client is not None:
        return await _send(client)
    async with httpx.AsyncClient(timeout=httpx.Timeout(300, connect=10)) as own:
        return await _send(own)


_GEMINI_GEN_CONFIG_ALIASES = (
    ("temperature", "temperature"),
    ("top_p", "topP"),
    ("topP", "topP"),
    ("top_k", "topK"),
    ("topK", "topK"),
    ("seed", "seed"),
    ("max_output_tokens", "maxOutputTokens"),
    ("maxOutputTokens", "maxOutputTokens"),
    ("candidate_count", "candidateCount"),
    ("candidateCount", "candidateCount"),
)


def _gemini_model_id(model: str, base_url: str) -> str:
    m = model.strip().removeprefix("models/")
    host = (urlsplit(base_url).hostname or "").lower()
    if (host == "googleapis.com" or host.endswith(".googleapis.com")) and m.startswith("google/"):
        m = m.removeprefix("google/")
    return m


def _build_gemini_request(
    p: ProviderInfo,
    model: str,
    extra: dict[str, Any],
    prompt: str,
    *,
    references: Sequence[tuple[bytes, str]],
    aspect_ratio: str | None,
    output: ImageOptions,
) -> tuple[str, dict[str, str], dict[str, Any]]:
    if output.output_format == "gif":
        raise ImageError("当前 Gemini 生图模型不支持生成 GIF 动图")

    params = dict(extra)
    # OpenAI image options have no top-level equivalent on Gemini generateContent.
    params.pop("output_format", None)
    params.pop("frame_count", None)
    params.pop("frame_duration_ms", None)

    raw_gen = params.pop("generationConfig", None)
    gen_config: dict[str, Any] = dict(raw_gen) if isinstance(raw_gen, dict) else {}

    for src, dst in _GEMINI_GEN_CONFIG_ALIASES:
        if src in params:
            val = params.pop(src)
            if val is not None:
                gen_config[dst] = val

    raw_modalities = params.pop("responseModalities", None)
    if raw_modalities is None:
        raw_modalities = params.pop("response_modalities", None)
    else:
        params.pop("response_modalities", None)
    if raw_modalities is not None:
        gen_config["responseModalities"] = raw_modalities
    elif "responseModalities" not in gen_config:
        bare = model.strip().rsplit("/", 1)[-1].lower()
        # Gemini 2.0 image generation required TEXT+IMAGE; Nano Banana (2.5 / 3.x) supports IMAGE-only.
        gen_config["responseModalities"] = ["TEXT", "IMAGE"] if bare.startswith("gemini-2.0-") else ["IMAGE"]

    raw_image_cfg = params.pop("imageConfig", None)
    image_cfg: dict[str, Any] = {}
    if isinstance(gen_config.get("imageConfig"), dict):
        image_cfg.update(gen_config["imageConfig"])
    if isinstance(raw_image_cfg, dict):
        image_cfg.update(raw_image_cfg)

    configured_ratio = params.pop("aspect_ratio", None)
    if configured_ratio is None:
        configured_ratio = params.pop("aspectRatio", None)
    else:
        params.pop("aspectRatio", None)
    ratio = aspect_ratio or configured_ratio
    if ratio:
        image_cfg["aspectRatio"] = ratio

    image_size = params.pop("image_size", None)
    if image_size is None:
        image_size = params.pop("imageSize", None)
    else:
        params.pop("imageSize", None)
    if image_size:
        image_cfg["imageSize"] = image_size

    if image_cfg:
        gen_config["imageConfig"] = image_cfg

    raw_thinking = params.pop("thinkingConfig", None)
    thinking_cfg: dict[str, Any] = {}
    if isinstance(gen_config.get("thinkingConfig"), dict):
        thinking_cfg.update(gen_config["thinkingConfig"])
    if isinstance(raw_thinking, dict):
        thinking_cfg.update(raw_thinking)
    if (budget := params.pop("thinking_budget", None)) is not None and not isinstance(budget, bool):
        thinking_cfg["thinkingBudget"] = int(budget)
    if (level := params.pop("thinking_level", None)) is not None:
        thinking_cfg["thinkingLevel"] = level
    if thinking_cfg:
        gen_config["thinkingConfig"] = thinking_cfg

    parts: list[dict[str, Any]] = [{"text": prompt}]
    for data, mime in references:
        parts.append({"inlineData": {"mimeType": mime, "data": base64.b64encode(data).decode()}})

    body: dict[str, Any] = {
        **params,
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": gen_config,
    }

    headers = {"User-Agent": APP_CONFIG.llm_user_agent, **p.headers}
    if p.api_key and "x-goog-api-key" not in {k.lower() for k in headers}:
        headers["x-goog-api-key"] = p.api_key

    model_id = _gemini_model_id(model, p.base_url)
    url = f"{gemini_root(p.base_url)}/v1beta/models/{model_id}:generateContent"
    return url, headers, body


def _parse_gemini_response(data: dict[str, Any], label: str) -> GeneratedImages:
    images: list[tuple[bytes, str]] = []
    texts: list[str] = []
    finish_notes: list[str] = []

    candidates = data.get("candidates")
    for cand in candidates if isinstance(candidates, list) else ():
        if not isinstance(cand, dict):
            continue
        reason = cand.get("finishReason")
        if isinstance(reason, str) and reason and reason != "STOP":
            msg = cand.get("finishMessage")
            finish_notes.append(f"{reason}: {msg}" if isinstance(msg, str) and msg.strip() else reason)
        content = cand.get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        for part in parts if isinstance(parts, list) else ():
            if not isinstance(part, dict) or part.get("thought"):
                continue
            inline = part.get("inlineData") or part.get("inline_data")
            if isinstance(inline, dict):
                b64 = inline.get("data")
                mime = str(inline.get("mimeType") or inline.get("mime_type") or "image/png")
                if isinstance(b64, str) and b64 and mime.startswith("image/"):
                    images.append((base64.b64decode(b64), mime))
                    continue
            text = part.get("text")
            if isinstance(text, str) and text.strip():
                texts.append(text.strip())

    if not images:
        feedback = data.get("promptFeedback")
        if isinstance(feedback, dict) and (block_reason := feedback.get("blockReason")):
            block_msg = feedback.get("blockReasonMessage")
            detail = f"：{block_msg}" if isinstance(block_msg, str) and block_msg.strip() else ""
            raise ImageError(f"请求被拦截（{block_reason}）{detail}")
        summary = " ".join(texts).strip()
        if finish_notes:
            note = "；".join(finish_notes)
            detail = f"：{summary[:300]}" if summary else ""
            raise ImageError(f"没有返回图片（{note}）{detail}")
        if summary:
            raise ImageError(f"没有返回图片：{summary[:300]}")
        raise ImageError("没有返回图片")

    usage = data.get("usageMetadata")
    if not isinstance(usage, dict):
        usage = {}
    input_tokens = int(usage.get("promptTokenCount") or 0)
    cand_tokens = int(usage.get("candidatesTokenCount") or 0)
    thought_tokens = int(usage.get("thoughtsTokenCount") or 0)
    output_tokens = cand_tokens + thought_tokens
    total_tokens = int(usage.get("totalTokenCount") or 0)
    if output_tokens == 0 and total_tokens > input_tokens:
        output_tokens = total_tokens - input_tokens
    return GeneratedImages(images, label, input_tokens, output_tokens, None)


def _extract_error_message(data: Any) -> str | None:
    if isinstance(data, list) and data:
        data = data[0]
    if not isinstance(data, dict):
        return None
    error = data.get("error")
    if isinstance(error, dict):
        msg = error.get("message")
        return str(msg) if msg else None
    if isinstance(error, str) and error.strip():
        return error.strip()
    return None


async def generate(
    p: ProviderInfo,
    model: str,
    params: dict[str, Any],
    prompt: str,
    *,
    references: Sequence[tuple[bytes, str]] = (),
    aspect_ratio: str | None = None,
    client: httpx.AsyncClient | None = None,
    options: ImageOptions | None = None,
) -> GeneratedImages:
    """OpenAI generations/edits, OpenRouter images, or Gemini native generateContent."""
    caps = p.caps.get(model)
    try:
        mode = resolve_image_api(
            p.base_url, model, params.get("api", "auto"), catalog_id=caps.catalog_id if caps else None
        )
    except ValueError as e:
        raise ImageError(str(e)) from e
    extra = {k: v for k, v in params.items() if k != "api"}
    if options is not None:
        if options.output_format is not None and options.output_format != "gif":
            # Frame defaults belong to the route's GIF format, not a requested still image.
            extra.pop("frame_count", None)
            extra.pop("frame_duration_ms", None)
        extra.update(options.model_dump(exclude_none=True))
    try:
        output = ImageOptions.model_validate(extra)
    except ValueError as e:
        raise ImageError(f"图片输出参数无效：{e}") from e
    headers = {"User-Agent": APP_CONFIG.llm_user_agent, **p.headers}
    if p.api_key:
        headers["Authorization"] = f"Bearer {p.api_key}"
    label = f"{p.name}/{model}"
    base = p.base_url.rstrip("/")

    try:
        if mode == "gemini":
            url, gemini_headers, gemini_body = _build_gemini_request(
                p, model, extra, prompt, references=references, aspect_ratio=aspect_ratio, output=output
            )
            resp = await _post_image_request(client, url, headers=gemini_headers, json_body=gemini_body)
        elif mode == "openrouter":
            body: dict[str, Any] = {**extra, "model": model, "prompt": prompt, "n": 1}
            if aspect_ratio:
                body["aspect_ratio"] = aspect_ratio
            if references:
                body["input_references"] = [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{base64.b64encode(data).decode()}"},
                    }
                    for data, mime in references
                ]
            resp = await _post_image_request(client, f"{base}/images", headers=headers, json_body=body)
        else:
            payload: dict[str, Any] = {**extra, "model": model, "prompt": prompt, "n": 1}
            configured_ratio = payload.pop("aspect_ratio", None)
            ratio = aspect_ratio or configured_ratio
            if ratio and "size" not in payload:
                profile_model = caps.catalog_id if caps else model
                size = _openai_size(profile_model, ratio)
                if output.output_format == "gif":
                    # Budget for up to 16 frames while preserving the ratio and 16-pixel alignment.
                    width, height = (int(edge) for edge in size.split("x"))
                    size = f"{width // 2}x{height // 2}"
                payload["size"] = size
            if references:
                field = "image" if len(references) == 1 else "image[]"
                files = [
                    (
                        field,
                        (f"ref-{idx}.{mime.removeprefix('image/').replace('jpeg', 'jpg') or 'png'}", data, mime),
                    )
                    for idx, (data, mime) in enumerate(references, 1)
                ]
                form_data = {k: _form_value(v) for k, v in payload.items() if v is not None}
                resp = await _post_image_request(
                    client, f"{base}/images/edits", headers=headers, form_data=form_data, files=files
                )
            else:
                resp = await _post_image_request(
                    client, f"{base}/images/generations", headers=headers, json_body=payload
                )
    except httpx.HTTPError as e:
        raise ImageError(f"请求失败：{type(e).__name__}") from e
    try:
        data = resp.json()
    except ValueError:
        data = None
    if resp.status_code >= 400 or not isinstance(data, dict):
        message = _extract_error_message(data)
        raise ImageError(f"{resp.status_code} {message or resp.text[:300] or resp.reason_phrase}")
    if mode == "gemini":
        return _parse_gemini_response(data, label)
    default_mime = _IMAGE_FORMATS.get(
        str(data.get("output_format") or extra.get("output_format") or "").lower(), "image/png"
    )
    images = [
        (base64.b64decode(item["b64_json"]), str(item.get("media_type") or default_mime))
        for item in data.get("data") or []
        if isinstance(item, dict) and item.get("b64_json")
    ]
    if not images:
        raise ImageError("没有返回图片")
    usage = data.get("usage") or {}
    input_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    output_tokens = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    cost = usage.get("cost")
    return GeneratedImages(
        images, label, input_tokens, output_tokens, float(cost) if isinstance(cost, int | float) else None
    )
