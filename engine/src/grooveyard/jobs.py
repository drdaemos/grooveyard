"""Background jobs with progress, for work that takes seconds to minutes."""
from __future__ import annotations

import itertools
import logging
import threading
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

log = logging.getLogger(__name__)
_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="job")
_jobs: dict[int, dict[str, Any]] = {}
_ids = itertools.count(1)
_lock = threading.Lock()


def start(kind: str, fn: Callable[..., Any], *args: Any, key: str | None = None) -> dict:
    """Run fn(*args, progress) in the background. A running job with the same key is reused."""
    with _lock:
        if key:
            for j in _jobs.values():
                if j["key"] == key and j["status"] == "running":
                    return j
        jid = next(_ids)
        job = {"id": jid, "kind": kind, "key": key, "status": "running", "progress": 0.0, "message": "starting",
               "result": None, "error": None, "started_at": time.time(), "finished_at": None}
        _jobs[jid] = job

    def progress(fraction: float, message: str) -> None:
        job["progress"] = round(min(max(fraction, 0.0), 1.0), 3)
        job["message"] = message

    def run() -> None:
        try:
            job["result"] = fn(*args, progress)
            job["status"] = "done"
            job["progress"] = 1.0
            job["message"] = "done"
        except Exception as e:  # noqa: BLE001
            log.error("job %s failed: %s", kind, traceback.format_exc())
            job["status"] = "failed"
            job["error"] = str(e)
        finally:
            job["finished_at"] = time.time()

    _pool.submit(run)
    return job


def get(jid: int) -> dict | None:
    return _jobs.get(jid)


def active() -> list[dict]:
    cutoff = time.time() - 60
    return [j for j in _jobs.values() if j["status"] == "running" or (j["finished_at"] or 0) > cutoff]
