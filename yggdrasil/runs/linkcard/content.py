"""What a card shows of a post: the posts above it, the post, the one it quotes, each cut to a readable length."""

import re
from dataclasses import dataclass, field

from yggdrasil.domain.delivery.forward import strip_markdown
from yggdrasil.tools.post import Block, BlockKind, Media, Post, Site, media_label

# What a card is of, by site: these are the sites that have one.
SITE_NAMES: dict[Site, str] = {
    "x": "X 帖子",
    "weibo": "微博",
    "xiaohongshu": "小红书笔记",
    "bilibili": "B 站视频",
    "reddit": "Reddit 帖子",
    "youtube": "YouTube 视频",
}
MAX_ABOVE = 3  # posts of the conversation shown above the one that was asked for, the nearest ones
_MAIN_PHOTOS = 4
_SIDE_PHOTOS = 1  # a post above, a quoted post
_MAIN_CHARS = 800
_SIDE_CHARS = 300  # a post above, a quoted post, a community note
_SUMMARY_CHARS = 60
_MD_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!>~|^])")
_HIDDEN = 0xE000  # private use: an escaped mark waits here while the real marks are stripped


@dataclass(slots=True)
class Part:
    """A piece of text of a post, translated on its own."""

    kind: BlockKind
    text: str
    left_out: int = 0  # characters cut off the end
    translation: str = ""  # "": already Chinese, or nothing to translate
    votes: int = 0  # a poll option's


@dataclass(slots=True)
class Entry:
    post: Post
    parts: list[Part]
    photos: list[Media]  # the ones shown
    quote: "Entry | None" = None
    withheld: str = ""  # why neither the text nor the pictures are shown

    @property
    def more_photos(self) -> int:
        return len(self.post.media) - len(self.photos)


@dataclass(slots=True)
class Content:
    main: Entry
    above: list[Entry] = field(default_factory=list)
    skipped_above: int = 0
    more_below: int = 0  # the author's posts that go on from this one

    def entries(self) -> list[Entry]:
        """Every post of the card, in reading order."""
        return [e for top in (*self.above, self.main) for e in (top, top.quote) if e is not None]


def _part(block: Block, limit: int) -> Part | None:
    text = block.text.strip()
    if block.kind == "markdown":
        text = strip_markdown(_MD_ESCAPE.sub(lambda m: chr(_HIDDEN + ord(m[1])), text))
        text = re.sub("[\ue000-\ue07f]", lambda m: chr(ord(m[0]) - _HIDDEN), text)
    if not text:
        return None
    if block.kind == "note":
        limit = _SIDE_CHARS
    left_out = max(0, len(text) - limit)
    return Part(block.kind, text[:limit].rstrip() + "…" if left_out else text, left_out, votes=block.votes)


def _entry(post: Post, limit: int, photos: int) -> Entry:
    parts = [part for block in post.blocks if (part := _part(block, limit)) is not None]
    quote = _entry(post.quote, _SIDE_CHARS, _SIDE_PHOTOS) if post.quote is not None else None
    return Entry(post, parts, post.media[:photos], quote)


def lay_out(post: Post) -> Content:
    return Content(
        main=_entry(post, _MAIN_CHARS, _MAIN_PHOTOS),
        above=[_entry(p, _SIDE_CHARS, _SIDE_PHOTOS) for p in post.above[-MAX_ABOVE:]],
        skipped_above=len(post.above[:-MAX_ABOVE]),
        more_below=len(post.below),
    )


def described(content: Content) -> dict[str, str]:
    """The card in words, kept with the sent picture (``delivery.send.send_image``). What the card withholds is
    withheld here too: a request that quotes it must not hand it to a model again."""
    main = content.main
    post, name = main.post, SITE_NAMES[main.post.site]
    said = next((p.translation or p.text for p in main.parts), "") if not main.withheld else main.withheld
    said = " ".join(said.split())
    if len(said) > _SUMMARY_CHARS:
        said = said[:_SUMMARY_CHARS] + "…"
    lines = [f"这张图是 {name} 的卡片，内容如下（太长的只到卡片显示的部分）。原帖链接：{post.url}"]
    if any(m.kind == "video" for m in main.photos):
        lines.append("（视频只有封面，没有看过里面的内容）")
    if content.skipped_above:
        lines.append(f"（更早还有 {content.skipped_above} 条上文没有显示）")
    for entry in content.above:
        lines += ["", *_words(entry, "上文")]
    lines += ["", *_words(main, "帖子")]
    if content.more_below:
        lines += ["", f"（作者后面还接着发了 {content.more_below} 条，卡片没有显示）"]
    author = f"@{post.handle}" if post.handle else post.who
    return {"summary": f"{name}卡片 {author}：{said} {post.url}", "text": "\n".join(lines)}


def _words(entry: Entry, label: str) -> list[str]:
    post = entry.post
    lines = [" ".join(filter(None, (f"【{label}】{post.who}", post.when, *post.facts)))]
    if entry.withheld:
        lines.append(f"（{entry.withheld}，卡片没有显示它的内容）")
        return lines
    names = {"title": "标题", "article": "文章", "option": "投票选项", "note": "社区笔记"}
    for part in entry.parts:
        name = names.get(part.kind, "")
        votes = f"（{part.votes} 票）" if part.kind == "option" else ""
        lines.append(f"{name or '原文'}{votes}：{part.text}")
        if part.translation:
            lines.append(f"译文：{part.translation}")
    if post.media:
        lines.append("附件：" + "、".join(media_label(m) for m in post.media))
    if post.counts:
        lines.append("数据：" + "，".join(f"{c.label} {c.shown}" for c in post.counts))
    if entry.quote is not None:
        lines += _words(entry.quote, "引用的帖子")
    elif post.quote_gone:
        lines.append(f"引用的帖子：{post.quote_gone}")
    return lines
