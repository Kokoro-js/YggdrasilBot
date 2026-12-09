"""Gemini native image generation (Nano Banana / Gemini Flash & Pro Image) transport and provider discovery."""

import base64
import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from tests.support.files import png
from tests.support.routes import Routes
from yggdrasil import runtime
from yggdrasil.admin import providers as providers_api
from yggdrasil.admin import routes as routes_api
from yggdrasil.db.models import Provider
from yggdrasil.llm import registry
from yggdrasil.llm.catalog import ModelCaps
from yggdrasil.llm.images import ImageError, ImageOptions


def _gemini_ok(
    picture: bytes,
    *,
    mime: str = "image/png",
    thought_picture: bytes | None = None,
    text: str | None = None,
    snake_case: bool = False,
    usage: dict[str, Any] | None = None,
) -> httpx.Response:
    parts: list[dict[str, Any]] = []
    if thought_picture is not None:
        parts.append({"text": "planning layout...", "thought": True})
        parts.append(
            {
                "inlineData": {"mimeType": "image/png", "data": base64.b64encode(thought_picture).decode()},
                "thought": True,
            }
        )
    if text is not None:
        parts.append({"text": text})
    b64 = base64.b64encode(picture).decode()
    if snake_case:
        parts.append({"inline_data": {"mime_type": mime, "data": b64}})
    else:
        parts.append({"inlineData": {"mimeType": mime, "data": b64}})
    body: dict[str, Any] = {
        "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}],
        "usageMetadata": usage
        if usage is not None
        else {"promptTokenCount": 24, "candidatesTokenCount": 1290, "thoughtsTokenCount": 110, "totalTokenCount": 1424},
    }
    return httpx.Response(200, json=body)


@pytest.mark.parametrize(
    ("base_url", "model", "expected_path"),
    [
        (
            "https://generativelanguage.googleapis.com",
            "gemini-2.5-flash-image",
            "/v1beta/models/gemini-2.5-flash-image:generateContent",
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/openai",
            "models/gemini-3.1-flash-image-preview",
            "/v1beta/models/gemini-3.1-flash-image-preview:generateContent",
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta",
            "google/gemini-3-pro-image-preview",
            "/v1beta/models/gemini-3-pro-image-preview:generateContent",
        ),
        (
            "https://relay.example/v1",
            "nano-banana",
            "/v1beta/models/nano-banana:generateContent",
        ),
    ],
)
async def test_gemini_native_text_to_image_and_auth_headers(
    snapshot: Callable[..., runtime.Snapshot],
    base_url: str,
    model: str,
    expected_path: str,
) -> None:
    provider = runtime.ProviderInfo(1, "google", base_url, "AIza-secret", {"x-custom": "1"}, True, ())
    snapshot(providers={1: provider}, routes={"image": runtime.Route("image", 1, model, {}, None, None, {})})
    final_pic, draft_pic = png("green"), png("red")
    host = httpx.URL(base_url).host
    upstream = Routes({f"https://{host}{expected_path}": _gemini_ok(final_pic, thought_picture=draft_pic)})

    async with upstream.client() as client:
        gen = await registry.generate_images("一只戴墨镜的香蕉猫", aspect_ratio="16:9", client=client)

    req = upstream.seen[0]
    assert req.url.path == expected_path
    assert req.headers["x-goog-api-key"] == "AIza-secret"
    assert req.headers["x-custom"] == "1"
    # Native Google endpoints reject Bearer API keys as invalid OAuth2 tokens.
    assert "authorization" not in req.headers
    body = json.loads(req.content)
    assert body == {
        "contents": [{"role": "user", "parts": [{"text": "一只戴墨镜的香蕉猫"}]}],
        "generationConfig": {
            "responseModalities": ["IMAGE"],
            "imageConfig": {"aspectRatio": "16:9"},
        },
    }
    # Intermediate thought draft images are skipped; only the final image is returned.
    assert gen.images == [(final_pic, "image/png")]
    assert gen.model == f"google/{model}"
    assert (gen.input_tokens, gen.output_tokens, gen.cost) == (24, 1400, None)


async def test_gemini_reference_editing_and_advanced_params(snapshot: Callable[..., runtime.Snapshot]) -> None:
    base = "https://relay.example/v1"
    params = {
        "image_size": "2K",
        "aspect_ratio": "1:1",
        "thinking_level": "high",
        "temperature": 0.7,
        "tools": [{"googleSearch": {}}],
    }
    provider = runtime.ProviderInfo(2, "relay", base, "sk-relay", {}, True, ())
    snapshot(
        providers={2: provider},
        routes={
            "image_precise": runtime.Route("image_precise", 2, "gemini-3-pro-image-preview", params, None, None, {})
        },
    )
    ref_a, ref_b = png("red"), png("blue")
    out_pic = png("yellow")
    upstream = Routes(
        {
            "https://relay.example/v1beta/models/gemini-3-pro-image-preview:generateContent": _gemini_ok(
                out_pic, mime="image/jpeg", snake_case=True
            )
        }
    )

    async with upstream.client() as client:
        gen = await registry.generate_images(
            "把两张图合成海报",
            references=[(ref_a, "image/png"), (ref_b, "image/jpeg")],
            aspect_ratio="9:16",
            variant="precise",
            options=ImageOptions(output_format="png"),
            client=client,
        )

    body = json.loads(upstream.seen[0].content)
    assert "output_format" not in body
    assert body["tools"] == [{"googleSearch": {}}]
    assert body["generationConfig"] == {
        "temperature": 0.7,
        "responseModalities": ["IMAGE"],
        "imageConfig": {"aspectRatio": "9:16", "imageSize": "2K"},
        "thinkingConfig": {"thinkingLevel": "high"},
    }
    assert body["contents"] == [
        {
            "role": "user",
            "parts": [
                {"text": "把两张图合成海报"},
                {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(ref_a).decode()}},
                {"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(ref_b).decode()}},
            ],
        }
    ]
    assert gen.images == [(out_pic, "image/jpeg")]
    # Original route params dict must not be mutated.
    assert params["image_size"] == "2K"
    assert params["aspect_ratio"] == "1:1"


async def test_gemini_20_defaults_to_text_and_image_modalities(snapshot: Callable[..., runtime.Snapshot]) -> None:
    base = "https://generativelanguage.googleapis.com"
    provider = runtime.ProviderInfo(1, "google", base, "AIza-k", {}, True, ())
    snapshot(
        providers={1: provider},
        routes={"image": runtime.Route("image", 1, "gemini-2.0-flash-preview-image-generation", {}, None, None, {})},
    )
    upstream = Routes(
        {f"{base}/v1beta/models/gemini-2.0-flash-preview-image-generation:generateContent": _gemini_ok(png())}
    )
    async with upstream.client() as client:
        await registry.generate_images("画一朵云", client=client)
    body = json.loads(upstream.seen[0].content)
    assert body["generationConfig"]["responseModalities"] == ["TEXT", "IMAGE"]


async def test_gemini_alias_detected_via_catalog_id_and_explicit_openai_override(
    snapshot: Callable[..., runtime.Snapshot],
) -> None:
    base = "https://relay.example/v1"
    caps = {
        "banana-fast": ModelCaps(
            catalog_id="google/gemini-2.5-flash-image",
            vision=True,
            pdf=False,
            tools=False,
            reasoning=False,
            image_output=True,
        ),
    }
    provider = runtime.ProviderInfo(1, "relay", base, "sk-1", {}, True, ("banana-fast",), caps=caps)
    snapshot(providers={1: provider}, routes={"image": runtime.Route("image", 1, "banana-fast", {}, None, None, {})})
    upstream = Routes(
        {
            "https://relay.example/v1beta/models/banana-fast:generateContent": _gemini_ok(png()),
            "https://relay.example/v1/images/generations": httpx.Response(
                200, json={"data": [{"b64_json": base64.b64encode(png()).decode()}]}
            ),
        }
    )
    async with upstream.client() as client:
        await registry.generate_images("test", client=client)
    assert upstream.seen[-1].url.path == "/v1beta/models/banana-fast:generateContent"

    # Explicit api="openai" lets OpenAI-wrapped gateways serve nano-banana via /images/generations.
    snapshot(
        providers={1: provider},
        routes={"image": runtime.Route("image", 1, "nano-banana", {"api": "openai"}, None, None, {})},
    )
    async with upstream.client() as client:
        await registry.generate_images("test", aspect_ratio="16:9", client=client)
    assert upstream.seen[-1].url.path == "/v1/images/generations"
    assert upstream.seen[-1].headers["authorization"] == "Bearer sk-1"


async def test_gemini_rejects_gif_animation_before_request(snapshot: Callable[..., runtime.Snapshot]) -> None:
    provider = runtime.ProviderInfo(1, "google", "https://generativelanguage.googleapis.com", "AIza-k", {}, True, ())
    snapshot(
        providers={1: provider},
        routes={"image": runtime.Route("image", 1, "gemini-2.5-flash-image", {}, None, None, {})},
    )
    upstream = Routes()
    async with upstream.client() as client:
        with pytest.raises(ImageError, match="不支持生成 GIF"):
            await registry.generate_images(
                "眨眼动图",
                options=ImageOptions(output_format="gif", frame_count=4, frame_duration_ms=150),
                client=client,
            )
    assert upstream.seen == []


@pytest.mark.parametrize(
    ("response", "expected_error"),
    [
        (
            httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY", "blockReasonMessage": "blocked"}}),
            "请求被拦截（SAFETY）：blocked",
        ),
        (
            httpx.Response(
                200,
                json={"candidates": [{"finishReason": "IMAGE_SAFETY", "content": {"parts": []}}]},
            ),
            "没有返回图片（IMAGE_SAFETY）",
        ),
        (
            httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {"parts": [{"text": "I cannot generate that image."}]},
                        }
                    ]
                },
            ),
            "没有返回图片：I cannot generate that image.",
        ),
        (
            httpx.Response(400, json={"error": {"code": 400, "message": "Invalid aspectRatio"}}),
            "400 Invalid aspectRatio",
        ),
        (
            httpx.Response(403, json=[{"error": {"message": "API key not valid"}}]),
            "403 API key not valid",
        ),
    ],
)
async def test_gemini_refusal_and_error_messages(
    snapshot: Callable[..., runtime.Snapshot],
    response: httpx.Response,
    expected_error: str,
) -> None:
    base = "https://generativelanguage.googleapis.com"
    provider = runtime.ProviderInfo(1, "google", base, "AIza-k", {}, True, ())
    snapshot(
        providers={1: provider},
        routes={"image": runtime.Route("image", 1, "gemini-2.5-flash-image", {}, None, None, {})},
    )
    upstream = Routes({f"{base}/v1beta/models/gemini-2.5-flash-image:generateContent": response})
    async with upstream.client() as client:
        with pytest.raises(ImageError, match=expected_error.replace("（", r"\（").replace("）", r"\）")):
            await registry.generate_images("x", client=client)


async def test_fetch_models_supports_native_gemini_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    upstream = Routes(
        {
            "https://generativelanguage.googleapis.com/v1beta/models": httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "models/gemini-2.5-flash-image"},
                        {"name": "models/gemini-3.1-flash-image-preview"},
                    ]
                },
            )
        }
    )
    upstream.install(monkeypatch)
    monkeypatch.setattr(providers_api, "decrypt", lambda blob: blob.decode())
    p = Provider(
        name="google-native",
        base_url="https://generativelanguage.googleapis.com",
        api_key_enc=b"AIza-native",
        headers={},
        enabled=True,
        api_format="openai",
    )
    probe, ids, up_caps = await providers_api.fetch_models(p)
    assert probe.ok is True
    assert probe.model_count == 2
    assert ids == ["gemini-2.5-flash-image", "gemini-3.1-flash-image-preview"]
    assert up_caps == {}
    assert upstream.seen[0].headers["x-goog-api-key"] == "AIza-native"
    assert "authorization" not in upstream.seen[0].headers


async def test_route_validation_allows_gemini_api_for_images_only() -> None:
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        await routes_api.upsert_route(
            "sticker_pick",
            routes_api.RouteIn(provider_id=1, model="m", params={"api": "gemini"}),
            actor="admin",
        )
    assert exc_info.value.status_code == 422
    assert "auto / openrouter / openai" in str(exc_info.value.detail)

    with pytest.raises(HTTPException) as img_exc:
        await routes_api.upsert_route(
            "image",
            routes_api.RouteIn(provider_id=1, model="gemini-2.5-flash-image", params={"api": "bogus"}),
            actor="admin",
        )
    assert img_exc.value.status_code == 422
    assert "gemini" in str(img_exc.value.detail)
