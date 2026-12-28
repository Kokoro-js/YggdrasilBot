"""The ``xgg <link>`` command."""

import asyncio

from yggdrasil.agent.deps import Deps, Handles
from yggdrasil.config import APP_CONFIG
from yggdrasil.core.log import LOGGER
from yggdrasil.delivery.send import MessageDropped, send_image, send_plain, send_reply_text
from yggdrasil.execution import recalls
from yggdrasil.execution.runner import RunExecutor, RunPorts
from yggdrasil.ingest.normalize import normalize
from yggdrasil.llm.errors import describe
from yggdrasil.llm.registry import TaskNotConfigured
from yggdrasil.media import IMAGE_MAX_DOWNLOAD, compact_image, download, gif
from yggdrasil.pipeline import repeats
from yggdrasil.pipeline.invoke import admitted
from yggdrasil.qq.client import QQ
from yggdrasil.qq.model import Incoming
from yggdrasil.qq.state import identity, should_quote
from yggdrasil.runtime import snapshot
from yggdrasil.settings import Settings
from yggdrasil.tools import x
from yggdrasil.tools.errors import ToolError
from yggdrasil.tools.render import render
from yggdrasil.triggers.index import Resolved
from yggdrasil.xcard.card import load_pictures, page
from yggdrasil.xcard.content import Content, described, lay_out
from yggdrasil.xcard.translate import translate

_USAGE = "用法：xgg <X 帖子链接>，或者回复一条带链接的消息发 xgg。"


def find_post(incoming: Incoming, args: str) -> str | None:
    """The id of the first X post linked in the words after the command, in a card sent with them, else in the message
    they reply to."""
    links = [*args.split(), *normalize(incoming.segments).urls]
    if incoming.reply is not None:
        quoted = normalize(incoming.reply.segments)
        links += [*quoted.urls, *quoted.text.split()]
    # A bare number is an id to ``post_id``, but in a chat it is a number.
    return next((pid for link in links if "/" in link and (pid := x.post_id(link))), None)


async def run(qq: QQ, incoming: Incoming, resolved: Resolved) -> None:
    snap = snapshot()
    settings = snap.settings(incoming.group_id)
    pid = find_post(incoming, resolved.args)
    if pid is None:
        await send_reply_text(
            qq,
            group_id=incoming.group_id,
            user_id=incoming.user_id,
            trigger_message_id=incoming.message_id,
            settings=settings,
            text=_USAGE,
        )
        return

    async def start(watch: recalls.Watch) -> str:
        return await CardRun(qq, incoming, resolved, settings, pid, watch=watch).run()

    await admitted(
        qq,
        incoming,
        "xcard",
        settings,
        start,
        superuser=incoming.user_id in snap.superusers,
        repeat=repeats.card_key(incoming.group_id, pid),
    )


class CardRun:
    def __init__(
        self,
        qq: QQ,
        incoming: Incoming,
        resolved: Resolved,
        settings: Settings,
        pid: str,
        *,
        watch: recalls.Watch | None = None,
        ports: RunPorts | None = None,
    ) -> None:
        self.qq = qq
        self.incoming = incoming
        self.settings = settings
        self.pid = pid
        self.request_text = resolved.args or incoming.text
        self.exec = RunExecutor(
            qq,
            "xcard",
            settings,
            incoming.group_id,
            user_id=incoming.user_id,
            trigger_message_id=incoming.message_id,
            rule_id=resolved.rule_id,
            watch=watch,
            ports=ports,
        )

    async def run(self) -> str:
        async def _on_error(exc: Exception) -> None:
            await self.exec.signal(self.settings.interaction.failure_emoji, f"出错了：{describe(exc)[:300]}")

        return await self.exec.run(self._run, on_error=_on_error)

    async def _run(self) -> str:
        invocation_id = await self.exec.start_row(self.request_text)
        try:
            model = self.exec.ports.model("translate")
        except TaskNotConfigured:
            return await self._give_up("X 帖子翻译还没有配置模型，处理不了。", "任务 translate 没有配置模型路由")
        if not APP_CONFIG.render_url:
            return await self._give_up("没有配置渲染服务，发不了卡片。", "没有配置 YGG_RENDER_URL")
        try:
            post = await x.read_post(self.pid, x.provider(snapshot().search_providers))
        except ToolError as e:
            return await self._give_up(f"读不到这条帖子：{e}", str(e))

        content = lay_out(post)
        pictures = await load_pictures(content)
        seen = {n: [b for b in photos if b] for n, photos in enumerate(pictures.photos, 1)}
        for blob in (b for shown in seen.values() for b in shown):
            self.exec.notes.image(blob, "image/jpeg")
        ident = await identity(self.qq)
        self.exec.notes.bot = (ident.self_id, self.settings.persona.name)
        deps = Deps(
            self.qq,
            self.incoming.group_id,
            self.incoming.user_id,
            self.settings,
            Handles(),
            "translate",
            self_id=ident.self_id,
            trigger_message_id=self.incoming.message_id,
            invocation_id=str(invocation_id),
            request_text=self.request_text,
            notes=self.exec.notes,
        )
        if (ended := await translate(self.exec, model, deps, content, seen)) is not None:
            return ended

        html = page(content, pictures, self.settings.persona.name)
        (png, *_), warnings = await render("card", html, base_url=APP_CONFIG.render_url, max_images=1)
        for warning in warnings:
            LOGGER.warning("x card {}: {}", self.pid, warning)
        if self.exec.watch.stopped:
            return await self.exec.stopped()
        return await self._deliver(content, png, ident.self_id, ident.nickname)

    async def _give_up(self, words: str, error: str) -> str:
        await send_reply_text(
            self.qq,
            group_id=self.incoming.group_id,
            user_id=self.incoming.user_id,
            trigger_message_id=self.incoming.message_id,
            settings=self.settings,
            text=words,
        )
        return await self.exec.finish("failed", error)

    async def _deliver(self, content: Content, png: bytes, self_id: int, nickname: str) -> str:
        """The card, then the GIFs of the post as they move, together in one message."""
        group_id, user_id, message_id = self.incoming.group_id, self.incoming.user_id, self.incoming.message_id
        gifs = asyncio.create_task(_gifs(content))  # converted while the card is on its way
        try:
            picture = await asyncio.to_thread(compact_image, png, ours=True)
            try:
                sent = await send_plain(
                    self.qq,
                    group_id=group_id,
                    user_id=user_id,
                    reply_to=message_id
                    if should_quote(group_id, message_id, self.settings.interaction.quote_reply)
                    else None,
                    text="",
                    images=[picture],
                    self_id=self_id,
                    nickname=nickname,
                    card=described(content),
                )
            except MessageDropped:
                await self.exec.status_react(self.settings.interaction.review_emoji)
                return await self.exec.finish("dropped", None)
            if moving := await gifs:
                try:
                    await send_image(
                        self.qq,
                        group_id=group_id,
                        user_id=user_id,
                        reply_to=None,
                        images=moving,
                        text="",
                        self_id=self_id,
                        nickname=nickname,
                    )
                except Exception as e:  # the card is out: the run answered
                    LOGGER.warning("sending the gifs of x post {} failed: {!r}", self.pid, e)
        finally:
            gifs.cancel()
        return await self.exec.finish("ok", None, reply_qq_message_id=sent)


async def _gifs(content: Content) -> list[bytes]:
    """The GIFs of the post and of the one it quotes, unless the card withholds them."""
    entries = [e for e in (content.main, content.main.quote) if e is not None and not e.withheld]
    urls = [m.video for e in entries for m in e.photos if m.video]
    made = await asyncio.gather(*(_gif(url, gif.MAX_BYTES // len(urls)) for url in urls))
    return [g for g in made if g is not None]


async def _gif(url: str, max_bytes: int) -> bytes | None:
    try:
        video = await download(url, IMAGE_MAX_DOWNLOAD, guarded=True)
        return await asyncio.to_thread(gif.from_video, video, max_bytes)
    except Exception as e:
        LOGGER.warning("x gif {} failed: {!r}", url, e)
        return None
