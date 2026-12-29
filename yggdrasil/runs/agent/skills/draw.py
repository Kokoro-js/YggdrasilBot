"""The ``draw`` skill: the tools that make a picture (``render_*``, ``generate_image``).

Few chat requests need a picture, so chat runs offer these tools on demand instead of up front; a group still turns
each one on in ``tools.enabled``. tldr keeps its ``render_*`` tools at hand."""

from pydantic_ai.capabilities import Capability

from yggdrasil.runs.agent.deps import Deps
from yggdrasil.runs.agent.tools import tools_for

ID = "draw"
RENDER = ("render_mermaid", "render_markdown", "render_html")
GENERATE = "generate_image"

RENDER_DESCRIPTION = "把内容排成图片：表格、代码、对比；内容本身就是流程、时序、结构关系时画成图表"
GENERATE_DESCRIPTION = (
    "改图，或凭空画一张想象出来的图（这类请求直接加载它，不用先查证；"
    "真实存在的网页、界面、产品长什么样不归它，那是去工作区用浏览器截图）"
)
RENDER_INSTRUCTIONS = (
    "render_mermaid 只在内容明确该用图表表示时用：要讲的本身就是流程、时序、状态或结构关系，或者群友点名要流程图"
    "这类图；不要拿它给真实的网页、界面、产品画示意图。表格、代码、对比这类需要排版的内容用 render_markdown（必要时 "
    "render_html）。它们只生成图、返回 img#N 句柄，要发得把句柄写进回复里讲到它的那一节的 images；画错了不用管，"
    "没引用的图不会发，改好重画后只引用新的那张。"
)
GENERATE_INSTRUCTIONS = (
    "generate_image 只在两种情况下用：群友要改一张图（“把这张图改成……”），或者要一张凭空想象的画（“画一只……”）；"
    "这类请求不用先查证。群友想看真实存在的网页、界面、产品、UI 组件长什么样时不要用它：去工作区用浏览器打开截图，"
    "没有工作区就直说截不了，不要生成一张来代替。它只生成图、"
    "返回 img#N 句柄，要发得把句柄写进回复某一节的 images：只发图就选 mode=plain，正文留空或写一句话，不要再写一篇"
    "介绍；没引用的图不会发，重画后只引用要发的那张。"
)


def skill_tools(handler: str, names: list[str]) -> list[str]:
    """Which of the run's tools ``names`` the skill carries instead of the run offering them up front."""
    return [name for name in names if name in RENDER or name == GENERATE] if handler == "chat" else []


def capability(names: list[str]) -> Capability[Deps]:
    """The skill for one run, with the tools ``names`` (from ``skill_tools``; not empty)."""
    render, generate = any(name in RENDER for name in names), GENERATE in names
    described = [d for d, on in ((RENDER_DESCRIPTION, render), (GENERATE_DESCRIPTION, generate)) if on]
    told = [t for t, on in ((RENDER_INSTRUCTIONS, render), (GENERATE_INSTRUCTIONS, generate)) if on]
    return Capability[Deps](
        id=ID,
        description="；".join(described) + "。要做这些事时先加载它。",
        instructions="\n".join(told),
        tools=tools_for(names),
        defer_loading=True,
    )
