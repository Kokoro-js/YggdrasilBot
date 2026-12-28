"""What a site adapter makes of a link."""

import httpx

from tests.support.routes import Routes
from yggdrasil.tools.web import Extracted
from yggdrasil.tools.web.model import AdapterFn, AdapterResult


async def ask(adapter: AdapterFn, link: str, routes: Routes) -> AdapterResult:
    """The adapter's answer, with a client that follows redirects as the real one does."""
    async with routes.client(follow_redirects=True) as client:
        return await adapter(client, httpx.URL(link))


async def read(adapter: AdapterFn, link: str, routes: Routes) -> Extracted:
    """The page the adapter reads."""
    result = await ask(adapter, link, routes)
    assert isinstance(result, Extracted), link
    return result
