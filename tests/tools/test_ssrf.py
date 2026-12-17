import asyncio
import ipaddress
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import curl_cffi
import httpx
import pytest
from curl_cffi import CurlOpt

from tests.support.routes import Routes
from yggdrasil.tools import ssrf
from yggdrasil.tools.errors import ToolError


@pytest.fixture
def fake_dns(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    """Replace DNS with a table; unknown names fail like NXDOMAIN."""
    table: dict[str, list[str]] = {}

    async def resolve(host: str, port: int, dns_timeout: float | None) -> list[ssrf.IPAddress]:
        if host not in table:
            raise ToolError(f"无法解析域名 {host}")
        return [ipaddress.ip_address(a) for a in table[host]]

    monkeypatch.setattr(ssrf, "_resolve", resolve)
    return table


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/",
        "http://10.42.1.5:8080/",
        "http://172.16.0.1/",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://100.64.0.1/",
        "http://0.0.0.0/",
        "http://224.0.0.1/",
        "http://240.0.0.1/",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://[fe80::1]/",
        "http://[fd00::1]/",
        "http://[ff02::1]/",
        "http://[64:ff9b::a00:1]/",  # NAT64 of 10.0.0.1
        "http://[2002:7f00:1::]/",  # 6to4 of 127.0.0.1
        # inet_aton-style numeric hosts that browsers and libc accept
        "http://2130706433/",
        "http://0x7f000001/",
        "http://0177.0.0.1/",
        "http://127.1/",
        # internal names
        "http://LOCALHOST./",
        "http://api.localhost/",
        "http://redis:6379/",
        "http://ygg-postgres.ygg.svc.cluster.local/",
        "http://metadata.google.internal/",
        # schemes and credentials
        "file:///etc/passwd",
        "http://user:pass@example.com/",
    ],
)
async def test_rejects_non_public_targets_without_dns(url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # Every name resolves to a public address, so only the checks made before DNS can reject.
    async def public(host: str, port: int, dns_timeout: float | None) -> list[ssrf.IPAddress]:
        return [ipaddress.ip_address("93.184.215.14")]

    monkeypatch.setattr(ssrf, "_resolve", public)
    with pytest.raises(ToolError):
        await ssrf.check_url(url)


async def test_rejects_name_resolving_to_private(fake_dns: dict[str, list[str]]) -> None:
    fake_dns["evil.example.com"] = ["10.43.0.10"]
    with pytest.raises(ToolError, match="内网"):
        await ssrf.check_url("https://evil.example.com/")


async def test_rejects_when_any_resolved_address_is_private(fake_dns: dict[str, list[str]]) -> None:
    fake_dns["mixed.example.com"] = ["93.184.215.14", "::1"]
    with pytest.raises(ToolError):
        await ssrf.check_url("https://mixed.example.com/")


async def test_unresolvable_name_is_a_tool_error(fake_dns: dict[str, list[str]]) -> None:
    with pytest.raises(ToolError, match="无法解析"):
        await ssrf.check_url("https://nx.example.com/")


async def test_public_url_is_normalized(fake_dns: dict[str, list[str]]) -> None:
    fake_dns["example.com"] = ["93.184.215.14", "2606:2800:21f:cb07:6820:80da:af6b:8b2c"]
    assert await ssrf.check_url("  example.com/a?b=1#frag ") == "https://example.com/a?b=1"
    # Numeric public hosts are rewritten to dotted form so every consumer sees the same address.
    assert await ssrf.check_url("http://134744072/x") == "http://8.8.8.8/x"


async def test_connect_time_resolution_blocks_rebinding(fake_dns: dict[str, list[str]]) -> None:
    fake_dns["rebind.example.com"] = ["127.0.0.1"]
    backend = ssrf._GuardedBackend()
    with pytest.raises(ToolError):
        await backend.connect_tcp("rebind.example.com", 443)


async def test_every_redirect_hop_is_rechecked(monkeypatch: pytest.MonkeyPatch) -> None:
    routes = Routes(
        {"example.com": httpx.Response(302, headers={"Location": "http://169.254.169.254/latest/meta-data/"})}
    )
    routes.install(monkeypatch)
    async with ssrf.guarded_client() as client:
        with pytest.raises(ToolError):
            await client.get("https://example.com/start")
    assert [str(r.url) for r in routes.seen] == ["https://example.com/start"]


class _CurlResponse:
    def __init__(self, status_code: int, primary_ip: str, headers: dict[str, str] | None = None) -> None:
        self.status_code = status_code
        self.primary_ip = primary_ip
        self.headers = httpx.Headers(headers)  # case-insensitive, like curl_cffi's Headers
        self.charset_encoding = None
        self.astream_task = None  # the transfer is over: nothing to stop

    async def aiter_content(self) -> AsyncGenerator[bytes]:
        yield b"body"


@dataclass
class _Upstream:
    """Stands in for curl: records each hop's URL and DNS pins, answers from ``routes``."""

    routes: dict[str, _CurlResponse]
    hops: list[tuple[str, list[str]]] = field(default_factory=list)

    def session(self, **_: object) -> "_Upstream._Session":
        return _Upstream._Session(self)

    class _Session:
        def __init__(self, upstream: "_Upstream") -> None:
            self.upstream = upstream
            self.curl_options: dict[CurlOpt, object] = {}

        async def __aenter__(self) -> "_Upstream._Session":
            return self

        async def __aexit__(self, *_: object) -> None:
            return None

        @asynccontextmanager
        async def stream(self, method: str, url: str, **_: object) -> AsyncGenerator[_CurlResponse]:
            pins = self.curl_options[CurlOpt.RESOLVE]
            assert isinstance(pins, list)
            self.upstream.hops.append((url, pins))
            yield self.upstream.routes[url]


@pytest.fixture
def curl(monkeypatch: pytest.MonkeyPatch) -> _Upstream:
    upstream = _Upstream(routes={})
    monkeypatch.setattr(curl_cffi, "AsyncSession", upstream.session)
    return upstream


async def test_impersonated_redirects_are_vetted_and_pinned_per_hop(
    fake_dns: dict[str, list[str]], curl: _Upstream
) -> None:
    fake_dns["a.example.com"] = ["93.184.215.14"]
    fake_dns["b.example.com"] = ["93.184.215.15", "2606:2800:21f:cb07:6820:80da:af6b:8b2c"]
    curl.routes = {
        "https://a.example.com/x": _CurlResponse(302, "93.184.215.14", {"Location": "https://b.example.com/y"}),
        "https://b.example.com/y": _CurlResponse(200, "2606:2800:21f:cb07:6820:80da:af6b:8b2c", {"Content-Type": "t"}),
    }
    async with ssrf.impersonated_stream("https://a.example.com/x") as resp:
        body = b"".join([chunk async for chunk in resp.chunks])
    assert curl.hops == [
        ("https://a.example.com/x", ["a.example.com:443:93.184.215.14"]),
        ("https://b.example.com/y", ["b.example.com:443:93.184.215.15,[2606:2800:21f:cb07:6820:80da:af6b:8b2c]"]),
    ]
    assert (resp.url, resp.status_code, body) == ("https://b.example.com/y", 200, b"body")
    assert resp.headers == {"content-type": "t"}


async def test_impersonated_redirect_to_private_target_is_never_requested(
    fake_dns: dict[str, list[str]], curl: _Upstream
) -> None:
    fake_dns["a.example.com"] = ["93.184.215.14"]
    fake_dns["internal.example.com"] = ["10.43.0.10"]
    curl.routes = {
        "https://a.example.com/x": _CurlResponse(302, "93.184.215.14", {"Location": "http://internal.example.com/"}),
    }
    with pytest.raises(ToolError, match="内网"):
        async with ssrf.impersonated_stream("https://a.example.com/x"):
            pass
    assert [url for url, _ in curl.hops] == ["https://a.example.com/x"]


async def test_impersonated_rejects_connection_to_unvetted_address(
    fake_dns: dict[str, list[str]], curl: _Upstream
) -> None:
    fake_dns["a.example.com"] = ["93.184.215.14"]
    curl.routes = {"https://a.example.com/": _CurlResponse(200, "127.0.0.1")}
    with pytest.raises(ToolError):
        async with ssrf.impersonated_stream("https://a.example.com/"):
            pass


async def test_impersonated_redirect_chain_is_capped(fake_dns: dict[str, list[str]], curl: _Upstream) -> None:
    fake_dns["a.example.com"] = ["93.184.215.14"]
    curl.routes = {
        f"https://a.example.com/{n}": _CurlResponse(302, "93.184.215.14", {"Location": f"/{n + 1}"}) for n in range(10)
    }
    with pytest.raises(ToolError, match="重定向"):
        async with ssrf.impersonated_stream("https://a.example.com/0"):
            pass
    assert len(curl.hops) == ssrf.MAX_REDIRECTS + 1


async def test_leaving_an_impersonated_stream_ends_the_download(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real curl against a local server that never stops sending. Until v0.10.33 leaving the block waited for the
    whole body and queued it in memory, so no size cap or early reject of ``read_url`` held on this tier."""
    hung_up = asyncio.Event()

    async def endless(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.readuntil(b"\r\n\r\n")
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: video/mp4\r\nTransfer-Encoding: chunked\r\n\r\n")
        chunk = b"10000\r\n" + b"x" * 65536 + b"\r\n"
        deadline = time.monotonic() + 20
        try:
            while time.monotonic() < deadline:
                writer.write(chunk)
                await writer.drain()
        except OSError:
            hung_up.set()
        finally:
            writer.close()

    server = await asyncio.start_server(endless, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    loopback = ipaddress.ip_address("127.0.0.1")
    monkeypatch.setattr(ssrf, "_vet_static", lambda parsed: (parsed, parsed.host, loopback))  # the only stub
    try:
        started = time.monotonic()
        async with ssrf.impersonated_stream(f"http://127.0.0.1:{port}/big.mp4") as resp:
            assert resp.headers["content-type"] == "video/mp4"  # read_url rejects here, having read no body
        left_after = time.monotonic() - started
        await asyncio.wait_for(hung_up.wait(), 5)  # the server saw the connection go
    finally:
        server.close()

    assert left_after < 5
