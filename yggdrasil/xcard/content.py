"""What a card shows of a post: the posts above it, the post, the one it quotes, each cut to a readable length."""

from dataclasses import dataclass, field
from typing import Literal

from yggdrasil.tools import x

MAX_ABOVE = 3  # posts of the conversation shown above the one that was asked for, the nearest ones
_MAIN_PHOTOS = 4
_SIDE_PHOTOS = 1  # a post above, a quoted post
_MAIN_CHARS = 800
_SIDE_CHARS = 300  # a post above, a quoted post, a community note
_SUMMARY_CHARS = 60

Kind = Literal["text", "title", "article", "option", "note"]


@dataclass(slots=True)
class Part:
    """A piece of text of a post, translated on its own."""

    kind: Kind
    text: str
    left_out: int = 0  # characters cut off the end
    translation: str = ""  # "": already Chinese, or nothing to translate
    votes: int = 0  # a poll option's


@dataclass(slots=True)
class Entry:
    post: x.Post
    parts: list[Part]
    photos: list[x.Media]  # the ones shown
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


def _part(kind: Kind, text: str, limit: int, votes: int = 0) -> Part | None:
    text = text.strip()
    if not text:
        return None
    if len(text) <= limit:
        return Part(kind, text, votes=votes)
    return Part(kind, text[:limit].rstrip() + "…", left_out=len(text) - limit, votes=votes)


def _entry(post: x.Post, limit: int, photos: int) -> Entry:
    parts = [
        _part("text", post.text, limit),
        _part("title", post.article_title, limit),
        _part("article", post.article_text, limit),
        *(_part("option", label, limit, votes=votes) for label, votes in post.poll),
        _part("note", post.community_note, _SIDE_CHARS),
    ]
    quote = _entry(post.quote, _SIDE_CHARS, _SIDE_PHOTOS) if post.quote is not None else None
    return Entry(post, [p for p in parts if p is not None], post.media[:photos], quote)


def lay_out(post: x.Post) -> Content:
    # Ids grow with time, and a conversation holds the posts this one answers and the author's own that follow it.
    above = [p for p in post.thread if int(p.id) < int(post.id)]
    return Content(
        main=_entry(post, _MAIN_CHARS, _MAIN_PHOTOS),
        above=[_entry(p, _SIDE_CHARS, _SIDE_PHOTOS) for p in above[-MAX_ABOVE:]],
        skipped_above=len(above[:-MAX_ABOVE]),
        more_below=len(post.thread) - len(above),
    )


def described(content: Content) -> dict[str, str]:
    """The card in words, kept with the sent picture (``delivery.send.send_image``). What the card withholds is
    withheld here too: a request that quotes it must not hand it to a model again."""
    main = content.main
    said = next((p.translation or p.text for p in main.parts), "") if not main.withheld else main.withheld
    said = " ".join(said.split())
    if len(said) > _SUMMARY_CHARS:
        said = said[:_SUMMARY_CHARS] + "…"
    lines = [f"这张图是 X 帖子的翻译卡片，内容如下（太长的只到卡片显示的部分）。帖子链接：{main.post.url}"]
    if content.skipped_above:
        lines.append(f"（更早还有 {content.skipped_above} 条上文没有显示）")
    for entry in content.above:
        lines += ["", *_words(entry, "上文")]
    lines += ["", *_words(main, "帖子")]
    if content.more_below:
        lines += ["", f"（作者后面还接着发了 {content.more_below} 条，卡片没有显示）"]
    return {"summary": f"X 帖子卡片 @{main.post.handle}：{said} {main.post.url}", "text": "\n".join(lines)}


def _words(entry: Entry, label: str) -> list[str]:
    post = entry.post
    lines = [f"【{label}】{x.who(post)}" + (f" {x.when(post)}" if post.created_at else "")]
    if entry.withheld:
        lines.append(f"（{entry.withheld}，卡片没有显示它的内容）")
        return lines
    names = {"title": "文章标题", "article": "文章", "option": "投票选项", "note": "社区笔记"}
    for part in entry.parts:
        name = names.get(part.kind, "")
        votes = f"（{part.votes} 票）" if part.kind == "option" else ""
        lines.append(f"{name or '原文'}{votes}：{part.text}")
        if part.translation:
            lines.append(f"译文：{part.translation}")
    if post.media:
        lines.append("附件：" + "、".join(x.media_label(m) for m in post.media))
    if shown := x.stats(post):
        lines.append(f"数据：{shown}")
    if entry.quote is not None:
        lines += _words(entry.quote, "引用的帖子")
    elif post.quote_gone:
        lines.append(f"引用的帖子：{post.quote_gone}")
    return lines
