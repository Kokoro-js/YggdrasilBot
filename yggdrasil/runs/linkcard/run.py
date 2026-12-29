"""The ``xgg <link>`` command."""

import asyncio

from yggdrasil.core.config import APP_CONFIG
from yggdrasil.core.errors import ToolError
from yggdrasil.core.log import LOGGER
from yggdrasil.core.runtime import snapshot
from yggdrasil.core.settings import Settings
from yggdrasil.domain.delivery.send import MessageDropped, send_image, send_plain, send_reply_text
from yggdrasil.domain.media import IMAGE_MAX_DOWNLOAD, compact_image, download, gif
from yggdrasil.domain.triggers.index import Resolved
from yggdrasil.llm.errors import describe
from yggdrasil.llm.registry import TaskNotConfigured
from yggdrasil.qq.client import QQ
from yggdrasil.qq.model import Incoming
from yggdrasil.qq.normalize import normalize
from yggdrasil.qq.state import identity, should_quote
from yggdrasil.runs.execution import recalls
from yggdrasil.runs.execution.admission import admitted
from yggdrasil.runs.execution.runner import RunExecutor, RunPorts
from yggdrasil.runs.linkcard.card import Pictures, load_pictures, page
from yggdrasil.runs.linkcard.content import SITE_NAMES, Content, described, lay_out
from yggdrasil.runs.linkcard.translate import needs_model, translate
from yggdrasil.tools.render import render
from yggdrasil.tools.web.adapters import card_target
from yggdrasil.tools.web.fetch import read_post
from yggdrasil.tools.web.model import CardTarget

_USAGE = f"用法：xgg <链接>，或者回复一条带链接的消息发 xgg。现在能做卡片的有：{'、'.join(SITE_NAMES.values())}。"


def find_link(incoming: Incoming, args: str) -> CardTarget | None:
    """The first link with a card in the words after the command, in a card sent with them, else in the message they
    reply to."""
    links = [*args.split(), *normalize(incoming.segments).urls]
    if incoming.reply is not None:
        quoted = normalize(incoming.reply.segments)
        links += [*quoted.urls, *quoted.text.split()]
    return next((target for link in links if (target := card_target(link))), None)


async def run(qq: QQ, incoming: Incoming, resolved: Resolved) -> None:
    snap = snapshot()
    settings = snap.settings(incoming.group_id)
    target = find_link(incoming, resolved.args)
    if target is None:
        await send_reply_text(
            qq,
            group_id=incoming.group_id,
            user_id=incoming.user_id,
            trigger_message_id=incoming.message_id,
            quote=settings.interaction.quote_reply,
            text=_USAGE,
        )
        return

    async def start(watch: recalls.Watch) -> str:
        return await CardRun(qq, incoming, resolved, settings, target.url, watch=watch).run()

    await admitted(
        qq,
        incoming,
        "linkcard",
        settings,
        start,
        superuser=incoming.user_id in snap.superusers,
        repeat=f"ygg:repeat:{incoming.group_id}:card:{target.key}" if incoming.group_id is not None else None,
    )


class CardRun:
    def __init__(
        self,
        qq: QQ,
        incoming: Incoming,
        resolved: Resolved,
        settings: Settings,
        url: str,
        *,
        watch: recalls.Watch | None = None,
        ports: RunPorts | None = None,
    ) -> None:
        self.qq = qq
        self.incoming = incoming
        self.settings = settings
        self.url = url
        self.request_text = resolved.args or incoming.text
        self.exec = RunExecutor(
            qq,
            "linkcard",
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
        await self.exec.start_row(self.request_text)
        if not APP_CONFIG.render_url:
            return await self._give_up("没有配置渲染服务，发不了卡片。", "没有配置 YGG_RENDER_URL")
        try:
            content = lay_out(await read_post(self.url))
        except ToolError as e:
            return await self._give_up(f"读不到这个链接：{e}", str(e))
        pictures = await load_pictures(content)
        if needs_model(content) and (ended := await self._translate(content, pictures)):
            return ended

        html = page(content, pictures, self.settings.persona.name)
        (png, *_), warnings = await render("card", html, base_url=APP_CONFIG.render_url, max_images=1)
        for warning in warnings:
            LOGGER.warning("card of {}: {}", self.url, warning)
        if self.exec.watch.stopped:
            return await self.exec.stopped()
        return await self._deliver(content, pictures, png)

    async def _translate(self, content: Content, pictures: Pictures) -> str | None:
        """``translate``; the status of a run that ended here, else None."""
        try:
            model = self.exec.ports.model("translate")
        except TaskNotConfigured:
            return await self._give_up("卡片翻译还没有配置模型，处理不了。", "任务 translate 没有配置模型路由")
        seen = {n: [b for b in photos if b] for n, photos in enumerate(pictures.photos, 1)}
        for blob in (b for shown in seen.values() for b in shown):
            self.exec.notes.image(blob, "image/jpeg")
        self.exec.notes.bot = ((await identity(self.qq)).self_id, self.settings.persona.name)
        return await translate(self.exec, model, content, seen, self.request_text)

    async def _give_up(self, words: str, error: str) -> str:
        await self.exec.say(words)
        return await self.exec.finish("failed", error)

    async def _deliver(self, content: Content, pictures: Pictures, png: bytes) -> str:
        """The card, then the GIFs of the post as they move, together in one message."""
        group_id, user_id, message_id = self.incoming.group_id, self.incoming.user_id, self.incoming.message_id
        gifs = asyncio.create_task(_gifs(content, pictures))  # converted while the card is on its way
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
                    )
                except Exception as e:  # the card is out: the run answered
                    LOGGER.warning("sending the gifs of {} failed: {!r}", self.url, e)
        finally:
            gifs.cancel()
        return await self.exec.finish("ok", None, reply_qq_message_id=sent)


async def _gifs(content: Content, pictures: Pictures) -> list[bytes]:
    """The GIFs of the post and of the one it quotes, unless the card withholds them or the cover did not load: the
    model judged them by it."""
    urls = [
        m.video
        for entry, covers in zip(content.entries(), pictures.photos, strict=True)
        if (entry is content.main or entry is content.main.quote) and not entry.withheld
        for m, cover in zip(entry.photos, covers, strict=True)
        if m.video and cover
    ]
    made = await asyncio.gather(*(_gif(url, gif.MAX_BYTES // len(urls)) for url in urls))
    return [g for g in made if g is not None]


async def _gif(url: str, max_bytes: int) -> bytes | None:
    try:
        video = await download(url, IMAGE_MAX_DOWNLOAD, guarded=True)
        return await asyncio.to_thread(gif.from_video, video, max_bytes)
    except Exception as e:
        LOGGER.warning("card gif {} failed: {!r}", url, e)
        return None
