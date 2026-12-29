"""Trigger rules for routing tests."""

from typing import Any

from yggdrasil.core.runtime import TriggerRule


def rule(id: int, handler: str, match_type: str, patterns: tuple[str, ...] = (), **kw: Any) -> TriggerRule:
    """A global rule for everyone, without a cooldown; ``kw`` sets any other field."""
    base: dict[str, Any] = {"scope": "global", "group_id": None, "arg_template": None, "require_mention": False}
    base |= {"target": "quoted_or_self", "priority": 100, "cooldown_s": 0, "allowed_roles": ()}
    return TriggerRule(id=id, handler=handler, match_type=match_type, patterns=patterns, **(base | kw))


TLDR = rule(1, "tldr", "keyword_prefix", ("tldr",), priority=10)
