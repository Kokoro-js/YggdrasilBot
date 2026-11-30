"""Image generation transports and model-specific request sizing.

Business callers supply a prompt, references and a ratio. OpenAI and OpenRouter
wire formats, multipart encoding and response decoding live here.
"""

import base64
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field, model_validator

from yggdrasil.config import APP_CONFIG
from yggdrasil.llm.protocols import resolve_api
from yggdrasil.runtime import ProviderInfo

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


class ImageError(Exception):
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
    """OpenAI generations/edits or OpenRouter images; provider parameters stay on this boundary."""
    try:
        mode = resolve_api(p.base_url, params.get("api", "auto"))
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
        if mode == "openrouter":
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
                caps = p.caps.get(model)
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
        error = data.get("error") if isinstance(data, dict) else None
        message = error.get("message") if isinstance(error, dict) else None
        raise ImageError(f"{resp.status_code} {message or resp.text[:300] or resp.reason_phrase}")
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
