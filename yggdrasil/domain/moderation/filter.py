"""Input filter: regular expressions that refuse a request before any model reads it."""

import re
from dataclasses import dataclass

from yggdrasil.core.settings import InputFilterSettings


@dataclass(frozen=True, slots=True)
class Hit:
    pattern: str
    line: str


def first_hit(cfg: InputFilterSettings, text: str) -> Hit | None:
    """The first line of ``text`` that a pattern matches; each line is searched on its own."""
    if not cfg.enabled or not cfg.patterns:
        return None
    patterns = [re.compile(p, re.IGNORECASE) for p in cfg.patterns]
    for line in text.splitlines():
        for pattern in patterns:
            if pattern.search(line):
                return Hit(pattern.pattern, line)
    return None
