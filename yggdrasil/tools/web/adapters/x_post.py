"""X (Twitter) posts, read through :mod:`yggdrasil.tools.x`."""

import httpx

from yggdrasil.core.errors import ToolError
from yggdrasil.core.log import LOGGER
from yggdrasil.core.runtime import snapshot
from yggdrasil.tools import x
from yggdrasil.tools.post import Post
from yggdrasil.tools.web.model import AdapterResult, Extracted


async def post(client: httpx.AsyncClient, url: httpx.URL) -> AdapterResult:
    try:
        post = await card(client, url)
    except x.PostGone:
        raise
    except ToolError as exc:
        LOGGER.warning("x post {} unreadable: {}", url, exc)
        return None  # FxTwitter down and no X API: the generic path may still get the text
    if post is None:
        return None
    return Extracted(
        final_url=post.url,
        title=f"{post.who} 在 X 上的帖子",
        text=x.format_post(post),
        via=post.via,
        images=[m.url for m in x.images(post)],
    )


def card_key(url: httpx.URL) -> str | None:
    pid = x.post_id(str(url))
    return f"x:{pid}" if pid is not None else None


async def card(_client: httpx.AsyncClient, url: httpx.URL) -> Post | None:
    pid = x.post_id(str(url))
    return await x.read_post(pid, snapshot().search_provider("x")) if pid is not None else None
