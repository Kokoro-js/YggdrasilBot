"""Per-run attachment handles (img#1, fwd#1, file#1, card#1, url#1) shown to the model and persisted across sessions."""

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from yggdrasil.ingest.normalize import normalize

_PREFIX = {"image": "img", "file": "file", "forward": "fwd", "card": "card", "url": "url"}
# What identifies an attachment, most specific first: a file, the content hash, the protocol's media handle, our kept
# copy of a picture the bot made or sent, a forward, a link.
_IDENTITY_KEYS = ("file_id", "sha1", "ref", "blob", "forward_id", "url")


def _identity(data: dict[str, Any]) -> tuple[str, str] | None:
    return next(((k, str(data[k])) for k in _IDENTITY_KEYS if data.get(k)), None)


@dataclass(slots=True)
class Handle:
    key: str
    kind: str  # image | file | forward | card | url (voice, video and mface have no tool, so no handle)
    data: dict[str, Any]


@dataclass
class Handles:
    """Short per-run handles (img#1, fwd#1, file#1, card#1, url#1) for the rich content the model is shown.

    Every rendering of a QQ message for the model registers its attachments here and writes the keys next to it
    (``register``), so anything visible can be passed to a tool; ``#<message id>`` refs into the chat history are
    resolved into handles on demand (``agent.tools.base.resolve_ref``).
    """

    items: dict[str, Handle] = field(default_factory=dict)
    _counters: Counter[str] = field(default_factory=Counter)

    def add(self, kind: str, data: dict[str, Any]) -> str | None:
        prefix = _PREFIX.get(kind)
        if prefix is None:
            return None
        # De-duplicate identical attachments (``_identity``).
        ident = _identity(data)
        for h in self.items.values():
            if h.kind == kind and ident is not None and _identity(h.data) == ident:
                return h.key
        self._counters[prefix] += 1
        key = f"{prefix}#{self._counters[prefix]}"
        self.items[key] = Handle(key, kind, data)
        return key

    def register(self, segments: list[dict[str, Any]], *, urls: bool = False) -> str:
        """Register a message's attachments (and, with ``urls``, the links in its text); the ``" (fwd#1, img#2)"``
        suffix to write after it, or ``""``."""
        norm = normalize(segments)
        keys = [key for att in norm.attachments if (key := self.add(att.kind, att.data))]
        if urls:
            keys += [key for url in norm.urls if (key := self.add("url", {"url": url}))]
        return f" ({', '.join(dict.fromkeys(keys))})" if keys else ""

    def get(self, key: str) -> Handle | None:
        return self.items.get(key.strip())

    def dump(self) -> dict[str, Any]:
        """JSON-safe, for a run kept for continuations or a job that resolves the run's handles later."""
        return {
            "items": [{"key": h.key, "kind": h.kind, "data": h.data} for h in self.items.values()],
            "counters": dict(self._counters),
        }

    @classmethod
    def load(cls, raw: dict[str, Any]) -> "Handles":
        items = {i["key"]: Handle(i["key"], i["kind"], i["data"]) for i in raw.get("items", [])}
        return cls(items, Counter(raw.get("counters", {})))
