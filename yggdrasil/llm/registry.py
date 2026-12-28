"""Task → model resolution against the runtime config, plus embedding/rerank/image/decision clients.

Chat models use the provider's ``api_format``: OpenAI Chat Completions, OpenAI Responses, or the
Anthropic Messages API (new-api serves both; its Claude channels only support tool calling via the
latter). Embeddings, rerank and model listing always use OpenAI-compatible routes.
"""

import base64
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, cast
from urllib.parse import urlparse

import httpx
from anthropic import AsyncAnthropic
from openai import AsyncOpenAI
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel
from pydantic_ai.profiles import ModelProfile, merge_profile
from pydantic_ai.profiles.anthropic import anthropic_model_profile
from pydantic_ai.profiles.google import google_model_profile
from pydantic_ai.profiles.grok import grok_model_profile
from pydantic_ai.profiles.meta import meta_model_profile
from pydantic_ai.profiles.mistral import mistral_model_profile
from pydantic_ai.profiles.openai import OpenAIJsonSchemaTransformer, OpenAIModelProfile, openai_model_profile
from pydantic_ai.providers.alibaba import AlibabaProvider
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.deepseek import DeepSeekProvider
from pydantic_ai.providers.moonshotai import MoonshotAIProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.zai import ZaiProvider
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import UsageLimits

from yggdrasil.config import APP_CONFIG
from yggdrasil.core.metrics import LLM_REQUESTS, LLM_TOKENS
from yggdrasil.llm import decisions
from yggdrasil.llm import images as image_api
from yggdrasil.llm.catalog import MANUAL_PREFIX, UPSTREAM_PREFIX, ModelCaps
from yggdrasil.llm.decisions import Answer, DecisionError, Question
from yggdrasil.llm.errors import note_fallback
from yggdrasil.llm.images import GeneratedImages, ImageOptions, ImageVariant
from yggdrasil.llm.protocols import gemini_root, resolve_api
from yggdrasil.llm.streaming import MeteredModel
from yggdrasil.runtime import ProviderInfo, Route, Snapshot, snapshot

type ApiFormat = Literal["openai", "openai_responses", "anthropic"]
OPENAI_API_FORMATS = frozenset({"openai", "openai_responses"})

TASKS = (
    "chat",
    "tldr",
    # Translates X posts for the cards of the xcard command.
    "translate",
    "quick_ack",
    "ops",
    # Agent tasks inside sandboxes (omp via the LLM relay); Anthropic or OpenAI format providers.
    "agent",
    "vision",
    # Describes, tags and moderates collected stickers (yggdrasil.stickers.tagging).
    "sticker",
    "moderation",
    "embedding",
    # Vectors of pictures and texts in one space (yggdrasil.gallery): a multimodal model on an OpenAI-style
    # /embeddings that takes image_url items, such as wemm-embedding-2b.
    "image_embedding",
    "rerank",
    "memory_topic",
    "memory_glossary",
    "memory_profile",
    "memory_digest",
    # Image generation (yggdrasil.llm.images): OpenRouter /images, OpenAI /images/generations + /edits,
    # and Gemini native :generateContent.
    "image",
    "image_precise",
    # Picks a sticker to drop into the chat (yggdrasil.stickers.drop): a decision model via OpenAI, OpenRouter,
    # or Google's Decisions API, not a chat model.
    "sticker_pick",
)
CHAT_TASKS = tuple(
    t
    for t in TASKS
    if t
    not in ("agent", "moderation", "embedding", "image_embedding", "rerank", "image", "image_precise", "sticker_pick")
)
# Capabilities a route's models must have; checked on save when the catalog knows the model.
# Agents with tools or structured output (pydantic-ai output tools) need tool calling.
TASK_NEEDS: dict[str, tuple[str, ...]] = {
    "vision": ("vision",),
    "sticker": ("vision", "tools"),
    "translate": ("vision", "tools"),
    "image": ("image_output",),
    "image_precise": ("image_output",),
    **dict.fromkeys(
        (
            "chat",
            "tldr",
            "ops",
            "agent",
            "memory_topic",
            "memory_glossary",
            "memory_profile",
            "memory_digest",
        ),
        ("tools",),
    ),
}

_SETTING_KEYS = {
    "temperature",
    "max_tokens",
    "top_p",
    "timeout",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "parallel_tool_calls",
    "extra_body",
    "extra_headers",
    # pydantic-ai's provider-neutral level (minimal … xhigh); validated in admin/routes.py.
    "thinking",
    "thinking_summary",
}
_EMBED_BATCH = 8


class TaskNotConfigured(RuntimeError):
    def __init__(self, task: str) -> None:
        super().__init__(f"no model route configured for task '{task}'")
        self.task = task


_clients: dict[tuple[int, str, str | None, str], AsyncOpenAI] = {}
_anthropic_clients: dict[tuple[int, str, str | None, str], AsyncAnthropic] = {}


def _client_key(p: ProviderInfo) -> tuple[int, str, str | None, str]:
    return (p.id, p.base_url, p.api_key, repr(sorted(p.headers.items())))


def openai_client(p: ProviderInfo) -> AsyncOpenAI:
    key = _client_key(p)
    client = _clients.get(key)
    if client is None:
        client = AsyncOpenAI(
            base_url=p.base_url,
            api_key=p.api_key or "unused",
            max_retries=1,
            timeout=180.0,
            default_headers={"User-Agent": APP_CONFIG.llm_user_agent, **p.headers},
        )
        _clients[key] = client
    return client


def anthropic_client(p: ProviderInfo) -> AsyncAnthropic:
    key = _client_key(p)
    client = _anthropic_clients.get(key)
    if client is None:
        # The SDK appends /v1/messages itself; providers store base URLs including /v1.
        base = p.base_url.removesuffix("/v1")
        client = AsyncAnthropic(
            base_url=base,
            api_key=p.api_key or "unused",
            max_retries=1,
            timeout=180.0,
            default_headers={"User-Agent": APP_CONFIG.llm_user_agent, **p.headers},
        )
        _anthropic_clients[key] = client
    return client


def _provider(snap: Snapshot, provider_id: int, task: str) -> ProviderInfo:
    p = snap.providers.get(provider_id)
    if p is None or not p.enabled:
        raise TaskNotConfigured(task)
    return p


def route(task: str, snap: Snapshot | None = None) -> Route:
    snap = snap or snapshot()
    r = snap.routes.get(task)
    if r is None:
        raise TaskNotConfigured(task)
    return r


@dataclass(frozen=True, slots=True)
class ResolvedModel:
    task: str
    model: Model
    settings: ModelSettings
    limits: UsageLimits
    label: str  # "provider/model" of the primary
    prompted: bool = False  # structured output is asked for in the instructions and answered as JSON text
    route_limits: Mapping[str, int] = field(default_factory=dict)  # explicit per-route overrides from console (M24)


# Newer Claude models (and some gateways) reject a forced tool_choice, which pydantic-ai sends for
# structured output. Without it the model gets tool_choice=auto and pydantic-ai retries if it answers
# in plain text. Route param ``forced_tool_choice: true`` restores forcing.
_NO_FORCED_TOOL_CHOICE = ModelProfile(supports_forced_tool_choice=False)


# models.dev provider ids → how the vendor writes its name.
_VENDORS = {
    "anthropic": "Anthropic",
    "openai": "OpenAI",
    "google": "Google",
    "deepseek": "DeepSeek",
    "xai": "xAI",
    "mistral": "Mistral",
    "alibaba": "Alibaba",
    "moonshotai": "Moonshot AI",
    "zhipuai": "Zhipu AI",
    "minimax": "MiniMax",
}

_VENDOR_ALIASES = {
    "moonshot": "moonshotai",
    "moonshotai": "moonshotai",
    "kimi": "moonshotai",
    "deepseek": "deepseek",
    "zhipu": "zhipuai",
    "zhipuai": "zhipuai",
    "zai": "zhipuai",
    "z-ai": "zhipuai",
    "alibaba": "alibaba",
    "qwen": "alibaba",
    "dashscope": "alibaba",
    "google": "google",
    "gemini": "google",
    "xai": "xai",
    "x-ai": "xai",
    "mistral": "mistral",
    "mistralai": "mistral",
    "meta": "meta",
    "meta-llama": "meta",
    "anthropic": "anthropic",
    "openai": "openai",
    "minimax": "minimax",
    "bytedance": "bytedance",
    "volcengine": "bytedance",
}

_HOST_VENDORS = (
    ("moonshot.cn", "moonshotai"),
    ("moonshot.ai", "moonshotai"),
    ("kimi.com", "moonshotai"),
    ("deepseek.com", "deepseek"),
    ("bigmodel.cn", "zhipuai"),
    ("z.ai", "zhipuai"),
    ("aliyuncs.com", "alibaba"),
    ("googleapis.com", "google"),
    ("api.x.ai", "xai"),
    ("mistral.ai", "mistral"),
    ("minimax.chat", "minimax"),
    ("minimaxi.com", "minimax"),
    ("minimax.io", "minimax"),
    ("api.openai.com", "openai"),
)

# OpenAI-compatible vendors whose reasoning models emit and require `reasoning_content` on multi-turn tool calls.
_REASONING_CONTENT_VENDORS = frozenset({"moonshotai", "deepseek", "zhipuai", "alibaba", "minimax", "bytedance"})


def display_name(p: ProviderInfo, model: str) -> str:
    """The model as users may see it: the catalog match, never our provider or gateway prefixes. Capabilities typed
    in by hand name no catalog entry, so such a model goes by its own id."""
    if (caps := p.caps.get(model)) and not caps.catalog_id.startswith(MANUAL_PREFIX):
        vendor, sep, name = caps.catalog_id.removeprefix(UPSTREAM_PREFIX).partition("/")
        if sep:
            return f"{_VENDORS.get(vendor, vendor.capitalize())}/{name}"
    return model.rsplit("/", 1)[-1]


_CLAUDE_VERSION = re.compile(r"claude-(opus|sonnet|haiku|fable|mythos)-(\d+)(?:-(\d{1,2}))?(?!\d)")
# The first version of each family that takes a system message and tool definitions between the messages
# (Anthropic's "Mid-conversation system messages and tool changes", read 2026-12-08). Sonnet 5 does not.
_INLINE_SINCE = {"fable": (5, 0), "mythos": (5, 0), "opus": (4, 8), "sonnet": (5, 5), "haiku": (5, 5)}
INLINE_TOOLS_BETA = "inline-tools-2026-09-15"


def _claude(model: str) -> tuple[str, tuple[int, int]] | None:
    """Family and version of a Claude model id; gateway prefixes are fine."""
    m = _CLAUDE_VERSION.search(model)
    return None if m is None else (m[1], (int(m[2]), int(m[3] or 0)))


def _takes_inline_tools(model: str) -> bool:
    claude = _claude(model)
    return claude is not None and claude[1] >= _INLINE_SINCE[claude[0]]


@dataclass(frozen=True, slots=True)
class Pinned:
    """What a conversation's earlier requests declared ahead of the messages, for a run that offers more tools than
    they did.

    A changed ``tools`` array loses the provider's prompt cache of the whole conversation. So the model sends the
    array as it was (``tools``: the names it had) and defines every other tool inside the conversation, where the
    run starts to have it: in the system message that starts with ``mark``, which the run's messages hold as a
    ``SystemPromptPart``. Everything before that message is then what the provider has cached."""

    tools: frozenset[str]
    mark: str


class _AnthropicModel(AnthropicModel):
    """Requests summarized thinking (via ``thinking_summary=True``) and, with ``pinned``, keeps the ``tools`` array
    of the conversation's earlier requests (``Pinned``)."""

    def __init__(self, name: str, *, provider: AnthropicProvider, profile: ModelProfile, pinned: Pinned | None) -> None:
        super().__init__(name, provider=provider, profile=profile, settings=ModelSettings(thinking_summary=True))
        self._pinned = pinned

    def _prepare_tools_and_tool_choice(
        self, model_settings: AnthropicModelSettings, model_request_parameters: ModelRequestParameters
    ) -> Any:
        tools, choice = super()._prepare_tools_and_tool_choice(model_settings, model_request_parameters)
        if self._pinned is not None:
            tools = [tool for tool in tools if tool.get("name") in self._pinned.tools]
        return tools, choice

    async def _map_message(
        self,
        messages: list[ModelMessage],
        model_request_parameters: ModelRequestParameters,
        model_settings: AnthropicModelSettings,
        **kwargs: Any,
    ) -> Any:
        system, mapped = await super()._map_message(messages, model_request_parameters, model_settings, **kwargs)
        if (pinned := self._pinned) is None:
            return system, mapped
        offered, _ = super()._prepare_tools_and_tool_choice(model_settings, model_request_parameters)
        for message in cast("list[dict[str, Any]]", mapped):
            blocks = message["content"]
            if message["role"] == "system" and str(blocks[0].get("text", "")).startswith(pinned.mark):
                # Defined by value: the definition is the entry the tools array would have held.
                message["content"] = [
                    *blocks,
                    *(
                        {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": tool}}
                        for tool in offered
                        if tool.get("name") not in pinned.tools
                    ),
                ]
                return system, mapped
        raise UserError(f"a run with pinned tools needs the system message that starts with {pinned.mark!r}")

    def _get_betas_and_extra_headers(self, *args: Any, **kwargs: Any) -> tuple[set[str], dict[str, str]]:
        betas, headers = super()._get_betas_and_extra_headers(*args, **kwargs)
        if self._pinned is not None:
            betas.add(INLINE_TOOLS_BETA)
        return betas, headers


def _anthropic_profile(name: str, forced_tool_choice: bool, *, inline_system: bool = False) -> ModelProfile:
    """pydantic-ai keys Claude's features (adaptive thinking, effort, structured output) by the bare model id, which
    gateways prefix (``cvp/claude-opus-5-5``); unrecognized, a Claude 5 got budget thinking without effort.

    Without ``forced_tool_choice`` structured output stays prompted (the schema in the instructions), as it was:
    native JSON-schema output next to function tools made Opus 5.5 end tldr runs with a junk
    ``render_markdown("x")`` call instead of the answer in about one run in seven, against one in forty prompted.

    ``inline_system``: a ``SystemPromptPart`` after the first request goes out as a system message where it stands
    (pydantic-ai leaves that off for every Claude and wraps the text in a user message)."""
    profile = AnthropicProvider.model_profile(name.rsplit("/", 1)[-1]) or ModelProfile()
    inline = ModelProfile(supports_inline_system_prompts=True) if inline_system else ModelProfile()
    if forced_tool_choice:
        return {**profile, **inline}
    return {**profile, **inline, **_NO_FORCED_TOOL_CHOICE, "default_structured_output_mode": "prompted"}


def _infer_openai_vendor(name: str, p: ProviderInfo) -> tuple[str | None, str]:
    """Identify ``(vendor, bare_model_name)`` from catalog metadata, model id prefix, bare name, or provider host."""
    if caps := p.caps.get(name):
        cid = caps.catalog_id
        if not cid.startswith(UPSTREAM_PREFIX):
            prefix, sep, rest = cid.partition("/")
            if sep and (v := _VENDOR_ALIASES.get(prefix.lower())):
                return v, rest.rsplit("/", 1)[-1]
    parts = [seg for seg in name.strip().split("/") if seg]
    bare = parts[-1] if parts else name
    for seg in parts[:-1]:
        if v := _VENDOR_ALIASES.get(seg.lower()):
            return v, bare
    low = bare.lower()
    if low.startswith(("kimi-", "moonshot-")):
        return "moonshotai", bare
    if low.startswith(("deepseek-", "r1")):
        return "deepseek", bare
    if low.startswith("glm-"):
        return "zhipuai", bare
    if low.startswith(("qwen", "qwq")):
        return "alibaba", bare
    if low.startswith("gemini-"):
        return "google", bare
    if low.startswith("grok-"):
        return "xai", bare
    if low.startswith(("mistral-", "codestral-", "ministral-", "magistral-", "pixtral-")):
        return "mistral", bare
    if low.startswith("llama-"):
        return "meta", bare
    if low.startswith("claude-"):
        return "anthropic", bare
    if low.startswith(("gpt-", "o1", "o3", "o4", "chatgpt-")):
        return "openai", bare
    if low.startswith("minimax-"):
        return "minimax", bare
    if low.startswith(("doubao-", "seed-")):
        return "bytedance", bare
    host = (urlparse(p.base_url).hostname or "").lower()
    for suffix, v in _HOST_VENDORS:
        if host == suffix or host.endswith(f".{suffix}"):
            return v, bare
    return None, bare


def _openai_profile(name: str, p: ProviderInfo, forced_tool_choice: bool) -> ModelProfile:
    """Resolve a vendor-aware OpenAI-compatible ``ModelProfile`` so reasoning models (Kimi, DeepSeek, GLM, Qwen,
    MiniMax, Gemini, GPT/o-series, ...) keep their thinking field, multi-turn ``reasoning_content`` send-back,
    and tool-choice compatibility even behind gateway prefixes."""
    vendor, bare = _infer_openai_vendor(name, p)
    base: ModelProfile | None = None
    if vendor == "moonshotai":
        base = MoonshotAIProvider.model_profile(bare)
    elif vendor == "deepseek":
        base = DeepSeekProvider.model_profile(bare)
    elif vendor == "zhipuai":
        base = ZaiProvider.model_profile(bare)
    elif vendor == "alibaba":
        base = AlibabaProvider.model_profile(bare)
    elif vendor == "google":
        base = google_model_profile(bare)
    elif vendor == "xai":
        base = grok_model_profile(bare)
    elif vendor == "mistral":
        base = mistral_model_profile(bare)
    elif vendor == "meta":
        base = meta_model_profile(bare)
    elif vendor == "anthropic":
        base = anthropic_model_profile(bare)
    elif vendor == "openai":
        base = openai_model_profile(bare)

    profile: ModelProfile = merge_profile(
        OpenAIModelProfile(
            json_schema_transformer=OpenAIJsonSchemaTransformer,
            openai_chat_thinking_field="reasoning_content",
        ),
        base,
    )
    caps = p.caps.get(name)
    is_qwen_reasoning = vendor == "alibaba" and bare.lower().startswith(("qwen3", "qwen-3", "qwq"))
    if (caps and caps.reasoning) or is_qwen_reasoning:
        if not profile.get("supports_thinking"):
            profile = merge_profile(profile, ModelProfile(supports_thinking=True))
    if vendor in _REASONING_CONTENT_VENDORS:
        profile = merge_profile(
            profile,
            OpenAIModelProfile(
                openai_chat_thinking_field="reasoning_content",
                openai_chat_send_back_thinking_parts="field",
            ),
        )
    if vendor == "google":
        # Gemini's OpenAI-compatible stream repeats cumulative usage totals on chunks and reports thinking
        # tokens in total_tokens instead of completion_tokens (matching pydantic-ai's OpenAIProvider defaults).
        profile = merge_profile(
            profile,
            OpenAIModelProfile(
                openai_chat_streaming_repeats_usage_totals=True,
                openai_chat_completion_tokens_omit_reasoning=True,
            ),
        )
    if not forced_tool_choice:
        profile = merge_profile(profile, _NO_FORCED_TOOL_CHOICE)
    return profile


def _build_model(
    task: str, name: str, p: ProviderInfo, forced_tool_choice: bool, pinned: Pinned | None = None
) -> Model:
    if p.api_format == "anthropic":
        provider = AnthropicProvider(anthropic_client=anthropic_client(p))
        profile = _anthropic_profile(name, forced_tool_choice, inline_system=pinned is not None)
        inner: Model = _AnthropicModel(name, provider=provider, profile=profile, pinned=pinned)
    else:
        model_cls = OpenAIResponsesModel if p.api_format == "openai_responses" else OpenAIChatModel
        inner = model_cls(
            name,
            provider=OpenAIProvider(openai_client=openai_client(p)),
            profile=_openai_profile(name, p, forced_tool_choice),
        )
    return MeteredModel(inner, task=task, label=f"{p.name}/{name}", display=display_name(p, name))


def chat_model(
    task: str,
    snap: Snapshot | None = None,
    *,
    default_limits: UsageLimits | None = None,
    pinned: Pinned | None = None,
) -> ResolvedModel:
    """``pinned`` (see ``Pinned``) is for a route that ``pins``."""
    snap = snap or snapshot()
    r = route(task, snap)
    primary_p = _provider(snap, r.provider_id, task)
    forced = bool(r.params.get("forced_tool_choice", False))
    primary = _build_model(task, r.model, primary_p, forced, pinned)
    model = primary
    if r.fallback_provider_id and r.fallback_model:
        fb_p = snap.providers.get(r.fallback_provider_id)
        if fb_p and fb_p.enabled:
            fallback = _build_model(task, r.fallback_model, fb_p, forced, pinned)
            model = FallbackModel(primary, fallback, fallback_on=note_fallback)
    settings: dict[str, Any] = {k: v for k, v in r.params.items() if k in _SETTING_KEYS}
    limits = default_limits or UsageLimits()
    if r.limits:
        limits = UsageLimits(
            request_limit=r.limits.get("request_limit", limits.request_limit),
            tool_calls_limit=r.limits.get("tool_calls_limit", limits.tool_calls_limit),
            total_tokens_limit=r.limits.get("total_tokens_limit", limits.total_tokens_limit),
        )
    prompted = primary_p.api_format == "anthropic" and not forced
    return ResolvedModel(
        task,
        model,
        ModelSettings(**settings),
        limits,
        f"{primary_p.name}/{r.model}",
        prompted,
        route_limits=dict(r.limits) if r.limits else {},
    )


def _served(task: str, snap: Snapshot) -> list[tuple[ProviderInfo, str]]:
    """Enabled primary and fallback ``(provider, model)`` pairs for ``task``; empty if route/primary is unavailable."""
    r = snap.routes.get(task)
    if r is None:
        return []
    primary = snap.providers.get(r.provider_id)
    if primary is None or not primary.enabled:
        return []
    pairs: list[tuple[ProviderInfo, str]] = [(primary, r.model)]
    if r.fallback_provider_id and r.fallback_model:
        fb = snap.providers.get(r.fallback_provider_id)
        if fb and fb.enabled:
            pairs.append((fb, r.fallback_model))
    return pairs


def route_caps(task: str, snap: Snapshot | None = None) -> list[ModelCaps | None]:
    """Capabilities of the route's primary and (enabled) fallback model; None where unknown."""
    return [p.caps.get(m) for p, m in _served(task, snap or snapshot())]


def pins(task: str, snap: Snapshot | None = None) -> bool:
    """Whether ``task``'s route can run with ``Pinned``: every model that may serve it is a Claude that takes tool
    definitions between the messages, on an Anthropic-format provider."""
    served = _served(task, snap or snapshot())
    return bool(served) and all(p.api_format == "anthropic" and _takes_inline_tools(m) for p, m in served)


def sees_images(task: str, snap: Snapshot | None = None) -> bool:
    """Whether every model that may serve ``task`` is known to accept image input."""
    caps = route_caps(task, snap)
    return bool(caps) and all(c is not None and c.vision for c in caps)


def record_usage(task: str, model: str, *, input_tokens: int, output_tokens: int, cached: int = 0) -> None:
    attrs = {"task": task, "model": model}
    LLM_REQUESTS.add(1, attrs)
    LLM_TOKENS.add(input_tokens, {**attrs, "direction": "input"})
    LLM_TOKENS.add(output_tokens, {**attrs, "direction": "output"})
    if cached:
        LLM_TOKENS.add(cached, {**attrs, "direction": "cached"})


async def embed(
    texts: list[str], *, snap: Snapshot | None = None, provider_id: int | None = None, model: str | None = None
) -> list[list[float]]:
    """Embed with the active embedding space (or an explicit provider/model during re-embedding)."""
    snap = snap or snapshot()
    if provider_id is None or model is None:
        if snap.embed_space is not None:
            provider_id, model = snap.embed_space.provider_id, snap.embed_space.model
        else:
            r = route("embedding", snap)
            provider_id, model = r.provider_id, r.model
    p = _provider(snap, provider_id, "embedding")
    out: list[list[float]] = []
    # CPU embedding runs ~220 tok/s and texts reach ~1900 tokens (EMBED_MAX_CHARS): 8 per request stays
    # well inside the client's 180 s timeout; 32 took ~270 s, timed out and was retried forever.
    for i in range(0, len(texts), _EMBED_BATCH):
        resp = await openai_client(p).embeddings.create(model=model, input=texts[i : i + _EMBED_BATCH])
        out.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
        if resp.usage:
            record_usage("embedding", model, input_tokens=resp.usage.prompt_tokens, output_tokens=0)
    return out


async def embed_mixed(task: str, inputs: Sequence[str | bytes]) -> list[list[float]]:
    """Embed texts and JPEGs with ``task``'s model, in one request. A JPEG goes as an ``image_url`` item: not part of
    OpenAI's own API, but how gateways serve multimodal embedding models."""
    r = route(task)
    p = _provider(snapshot(), r.provider_id, task)
    items: list[Any] = [
        i
        if isinstance(i, str)
        else {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64.b64encode(i).decode()}"}}
        for i in inputs
    ]
    resp = await openai_client(p).embeddings.create(model=r.model, input=items)
    if resp.usage:
        record_usage(task, r.model, input_tokens=resp.usage.prompt_tokens, output_tokens=0)
    return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]


async def rerank(
    query: str, documents: list[str], *, top_n: int | None = None, snap: Snapshot | None = None
) -> list[tuple[int, float]]:
    """Jina/Cohere-style ``POST {base}/rerank`` (llama.cpp ``--rerank`` and new-api both speak it)."""
    if not documents:
        return []
    snap = snap or snapshot()
    r = route("rerank", snap)
    p = _provider(snap, r.provider_id, "rerank")
    headers = {"User-Agent": APP_CONFIG.llm_user_agent, **p.headers}
    if p.api_key:
        headers["Authorization"] = f"Bearer {p.api_key}"
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(
            f"{p.base_url}/rerank",
            json={"model": r.model, "query": query, "documents": documents, "top_n": top_n or len(documents)},
            headers=headers,
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
    LLM_REQUESTS.add(1, {"task": "rerank", "model": r.model})
    return sorted(((int(x["index"]), float(x["relevance_score"])) for x in results), key=lambda t: -t[1])


async def generate_images(
    prompt: str,
    *,
    references: Sequence[tuple[bytes, str]] = (),
    aspect_ratio: str | None = None,
    client: httpx.AsyncClient | None = None,
    variant: ImageVariant = "fast",
    options: ImageOptions | None = None,
) -> GeneratedImages:
    """Resolve a configured image tier; never silently downgrade a precise request."""
    task = "image_precise" if variant == "precise" else "image"
    snap = snapshot()
    r = route(task, snap)
    p = _provider(snap, r.provider_id, task)
    result = await image_api.generate(
        p, r.model, r.params, prompt, references=references, aspect_ratio=aspect_ratio, client=client, options=options
    )
    record_usage(task, r.model, input_tokens=result.input_tokens, output_tokens=result.output_tokens)
    return result


@dataclass(frozen=True, slots=True)
class Decisions:
    answers: dict[str, Answer]
    model: str  # route label, provider/model
    input_tokens: int
    cost: float | None  # USD, when the provider reports it


async def decide(
    task: str,
    state: str | dict[str, Any],
    questions: Mapping[str, Question],
    *,
    client: httpx.AsyncClient | None = None,
) -> Decisions:
    """Typed decisions via OpenAI, OpenRouter, or Google; ``params.api`` overrides URL-based auto detection.

    Provider wire formats stay in ``decisions``; callers use typed questions and answers.
    """
    snap = snapshot()
    r = route(task, snap)
    p = _provider(snap, r.provider_id, task)
    params = dict(r.params)
    api = params.pop("api", "auto")
    try:
        mode = resolve_api(p.base_url, api)
    except ValueError as e:
        raise DecisionError(str(e)) from e
    body = {**params, "model": r.model, **decisions.encode(mode, state, questions)}
    headers = {"User-Agent": APP_CONFIG.llm_user_agent, **p.headers}
    base = p.base_url.rstrip("/")
    if mode == "google":
        url = f"{gemini_root(base)}/v1beta/decisions"
        if p.api_key:
            headers["x-goog-api-key"] = p.api_key  # a bearer token there has to be an OAuth one
    elif mode == "openai":
        url = base + "/decisions"
        if p.api_key:
            headers["Authorization"] = f"Bearer {p.api_key}"
    else:
        url = base.removesuffix("/v1") + "/alpha/decisions"
        if p.api_key:
            headers["Authorization"] = f"Bearer {p.api_key}"
    try:
        if client is not None:
            resp = await client.post(url, json=body, headers=headers)
        else:
            async with httpx.AsyncClient(timeout=httpx.Timeout(60, connect=10)) as own:
                resp = await own.post(url, json=body, headers=headers)
    except httpx.HTTPError as e:
        raise DecisionError(f"request failed: {type(e).__name__}") from e
    try:
        data = resp.json()
    except ValueError:
        data = None
    if resp.status_code >= 400 or not isinstance(data, dict):
        error = data.get("error") if isinstance(data, dict) else None
        message = error.get("message") if isinstance(error, dict) else None
        raise DecisionError(f"{resp.status_code} {message or resp.text[:300] or resp.reason_phrase}")
    answers = decisions.decode(mode, data.get("answers"), questions)
    usage = data.get("usage") or {}
    input_tokens = int(usage.get("input_tokens") or usage.get("total_input_tokens") or 0)  # the latter is Google's
    record_usage(task, r.model, input_tokens=input_tokens, output_tokens=int(usage.get("output_tokens") or 0))
    cost = usage.get("cost")
    return Decisions(
        answers, f"{p.name}/{r.model}", input_tokens, float(cost) if isinstance(cost, int | float) else None
    )
