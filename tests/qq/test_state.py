"""The bot's own QQ identity as the rest of the bot reads it."""

from tests.support.qq import FakeQQ
from yggdrasil.qq import state
from yggdrasil.qq.model import Login, QQError


async def test_a_failed_login_lookup_is_not_cached() -> None:
    outcomes: list[Login | Exception] = [QQError("transient"), Login(10001, "小树")]

    def _login() -> Login:
        nxt = outcomes.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    qq = FakeQQ({"login": _login}, self_id=10001)
    assert (await state.identity(qq)).nickname == "Bot"
    assert (await state.identity(qq)).nickname == "小树"
