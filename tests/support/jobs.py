"""Background jobs for tests that only need the record of one."""

import time
from typing import Any

from yggdrasil.sandbox.jobs import Job


def job(group_id: int, **fields: Any) -> Job:
    """A command job that started just now; ``fields`` sets anything else."""
    now = time.time()
    base: dict[str, Any] = {"id": "j1", "kind": "command", "user_id": 20001, "title": "网页", "spec": "make site"}
    base |= {"trigger_message_id": None, "invocation_id": None, "request_text": "", "workspace": "ws", "claim": "c"}
    base |= {"created_at": now, "deadline": now + 600}
    return Job(group_id=group_id, **(base | fields))
