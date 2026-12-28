"""Runs told to stop while they work: they stop and send no answer.

A run watches its trigger message (``watch``). The group's recall notice (``recall``) marks the watch and cancels the
tasks it guards (the agent and input moderation); the run checks ``Watch.stopped`` again before it answers. An admin
stopping a run from the console marks its watch the same way (``runner.stop``), with a line for the asker. Once the
answer is on its way, neither changes anything.
"""

import asyncio
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

RECALLED = "原消息已撤回"


class Watch:
    def __init__(self) -> None:
        self.stopped: str | None = None  # why the run was told to stop; None: it was not
        self.notice: str | None = None  # what the asker is told about it; None: nothing (their message is gone)
        self._tasks: set[asyncio.Task[Any]] = set()

    def guard(self, task: asyncio.Task[Any]) -> None:
        """Cancel ``task`` when the run is told to stop (at once, if it already was)."""
        if self.stopped:
            task.cancel()
            return
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def mark(self, why: str = RECALLED, notice: str | None = None) -> None:
        """Tell the run to stop; the first reason given stays."""
        if self.stopped is None:
            self.stopped, self.notice = why, notice
        for task in list(self._tasks):
            task.cancel()


_watches: dict[tuple[int, int], list[Watch]] = {}


@contextmanager
def watch(group_id: int | None, message_id: int) -> Generator[Watch]:
    """Watch a group message while the block runs (a private message is never recalled through a group notice)."""
    w = Watch()
    if group_id is None:
        yield w
        return
    key = (group_id, message_id)
    _watches.setdefault(key, []).append(w)
    try:
        yield w
    finally:
        watches = _watches[key]
        watches.remove(w)
        if not watches:
            del _watches[key]


def recall(group_id: int, message_id: int) -> bool:
    """The message was recalled: stop the runs it triggered. Returns whether there were any."""
    watches = _watches.get((group_id, message_id), [])
    for w in watches:
        w.mark()
    return bool(watches)
