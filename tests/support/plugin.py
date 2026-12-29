"""The bot's NoneBot plugin for tests."""

import warnings
from types import ModuleType

import nonebot


def load_plugin() -> ModuleType:
    """``yggdrasil.app.bot.plugin``, loaded without an adapter: routing does not need one."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "No adapters found", RuntimeWarning)
        return nonebot.require("yggdrasil.app.bot.plugin")
