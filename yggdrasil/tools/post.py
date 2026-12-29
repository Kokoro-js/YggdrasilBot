"""A post of any site as a card shows it (``runs.linkcard``). The site adapters that can make a card return one."""

from dataclasses import dataclass, field
from typing import Literal

from yggdrasil.tools.shapes import fmt_duration

type Site = Literal["x", "weibo", "xiaohongshu", "bilibili", "reddit", "youtube"]
type BlockKind = Literal["title", "text", "markdown", "article", "option", "note"]
type Icon = Literal[
    "replies", "reposts", "quotes", "likes", "views", "upvotes", "favorites", "plays", "coins", "danmaku", "shares"
]


@dataclass(slots=True)
class Media:
    kind: Literal["photo", "video", "gif"]
    url: str
    """The photo, or the video's preview image."""
    alt: str = ""
    duration_s: float | None = None
    video: str = ""
    """The mp4 of a gif."""


@dataclass(slots=True)
class Block:
    """A piece of a post's text, translated on its own."""

    kind: BlockKind
    text: str
    votes: int = 0  # a poll option's


@dataclass(slots=True)
class Count:
    icon: Icon
    label: str  # as the site calls it: 赞, 投币
    shown: str  # ready to show: some sites give only "1.2万" or "100万+"


@dataclass(slots=True)
class Post:
    site: Site
    url: str
    author: str
    handle: str = ""  # without the @
    avatar: str = ""
    when: str = ""  # in China time, or in the site's own words
    facts: list[str] = field(default_factory=list)  # what else the site says beside the author: a place, a forum
    blocks: list[Block] = field(default_factory=list)  # in reading order
    media: list[Media] = field(default_factory=list)
    counts: list[Count] = field(default_factory=list)
    quote: "Post | None" = None  # quoted or reposted
    quote_gone: str = ""  # why the quoted post can't be shown, when it can't
    above: list["Post"] = field(default_factory=list)  # what it answers, oldest first
    below: list["Post"] = field(default_factory=list)  # the author's posts that go on from this one
    reply_to: str = ""  # whom it answers, without the @; X only, like what follows
    via: str = ""  # the API it was read from

    @property
    def who(self) -> str:
        """``Name（@handle）`` for display."""
        if self.author and self.handle:
            return f"{self.author}（@{self.handle}）"
        return f"@{self.handle}" if self.handle else self.author or "未知作者"


def media_label(m: Media) -> str:
    if m.kind == "photo":
        return f"图片（{m.alt}）" if m.alt else "图片"
    label = "GIF 动图的封面" if m.kind == "gif" else "视频封面"
    if m.duration_s:
        label += f"，时长 {fmt_duration(round(m.duration_s))}"
    return label
