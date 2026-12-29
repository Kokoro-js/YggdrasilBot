"""V2EX: a topic and its replies from the old JSON API, as the topic pages sit behind a failing Cloudflare check."""

import asyncio
import re

import httpx

from yggdrasil.tools.shapes import as_dict, as_text, cn_time, epoch
from yggdrasil.tools.web.adapters.common import API_HEADERS, fragment_text, optional_json
from yggdrasil.tools.web.model import AdapterResult, Extracted

HOSTS = (
    "v2ex.com",
    "www.v2ex.com",
    "global.v2ex.com",
    "cn.v2ex.com",
    "hk.v2ex.com",
    "jp.v2ex.com",
    "de.v2ex.com",
    "us.v2ex.com",
    "fast.v2ex.com",
    "s.v2ex.com",
)
_V2EX = "https://www.v2ex.com"
_TOPIC_PATH_RE = re.compile(r"^/t/(\d{1,12})/?$")
_MAX_REPLIES = 200
# The replies endpoint sometimes hangs until Cloudflare gives up on it (522): the topic does not wait that long.
_REPLIES_TIMEOUT_S = 10


async def topic(client: httpx.AsyncClient, url: httpx.URL) -> AdapterResult:
    """A topic and its replies (all of them, in one answer) from the old JSON API."""
    match = _TOPIC_PATH_RE.match(url.path)
    if match is None:
        return None
    topic_id = str(int(match.group(1)))
    topics, replies = await asyncio.gather(
        optional_json(
            client.get(f"{_V2EX}/api/topics/show.json", params={"id": topic_id}, headers=API_HEADERS), "v2ex topic"
        ),
        optional_json(
            client.get(
                f"{_V2EX}/api/replies/show.json",
                params={"topic_id": topic_id},
                headers=API_HEADERS,
                timeout=_REPLIES_TIMEOUT_S,
            ),
            "v2ex replies",
        ),
    )
    found = topics[0] if isinstance(topics, list) and topics and isinstance(topics[0], dict) else None
    if found is None:
        return None  # missing, in a node that needs a login, or the API is down: the generic path says what it sees
    title = as_text(found.get("title")) or f"V2EX 主题 {topic_id}"
    # fragment_text converts remote HTML, slowly for hostile lists: off the event loop.
    text = await asyncio.to_thread(format_v2ex, found, replies if isinstance(replies, list) else None)
    return Extracted(f"{_V2EX}/t/{topic_id}", f"{title} - V2EX", text, "v2ex")


def format_v2ex(topic: dict, replies: list | None) -> str:
    """Title, facts and body of the topic, then its replies by floor; ``replies`` is ``None`` when they could not be
    read."""
    node, member = as_dict(topic.get("node")), as_dict(topic.get("member"))
    facts = [f"节点 {name}"] if (name := as_text(node.get("title")) or as_text(node.get("name"))) else []
    facts.append(f"作者 {as_text(member.get('username')) or '未知'}")
    if when := epoch(topic.get("created")):
        facts.append(cn_time(when))
    count = topic.get("replies")
    if isinstance(count, int) and not isinstance(count, bool):
        facts.append(f"{count} 条回复")
    lines = [as_text(topic.get("title")) or "（无标题）", " · ".join(facts)]
    rendered = as_text(topic.get("content_rendered"))
    if body := (fragment_text(rendered) if rendered.strip() else as_text(topic.get("content")).strip()):
        lines += ["", body]
    if replies is None:
        lines += ["", "（回复没能读到，只有主题内容）"]
    elif not replies:
        lines += ["", "（还没有回复）"]
    else:
        shown = replies[:_MAX_REPLIES]
        more = f"，只显示前 {len(shown)} 楼" if len(replies) > len(shown) else ""
        lines += ["", f"回复（共 {len(replies)} 条{more}，时间为北京时间）："]
        for floor, reply in enumerate(shown, 1):
            if isinstance(reply, dict):
                lines += ["", _reply(floor, reply)]
        if more:
            lines += ["", f"（后面还有 {len(replies) - len(shown)} 条回复没有显示）"]
    return "\n".join(lines)


def _reply(floor: int, reply: dict) -> str:
    who = as_text(as_dict(reply.get("member")).get("username")) or "未知"
    if when := epoch(reply.get("created")):
        who += f"（{when:%Y-%m-%d %H:%M}）"
    # The plain text: the rendered HTML turns every @mention into a link and drops image URLs.
    text = as_text(reply.get("content")).replace("\r\n", "\n").strip()
    if not text:
        text = fragment_text(as_text(reply.get("content_rendered")))
    body = "\n".join(line for line in text.splitlines() if line.strip())
    return f"#{floor} {who}：{body}"
