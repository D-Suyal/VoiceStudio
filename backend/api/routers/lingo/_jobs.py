"""Lingo's own background job queue.

The global ``core.tasks.task_manager`` runs one job at a time, so a long
Lingo job (a lesson render, a training run) there would hold up dubbing and
batch work. Lingo gets its own ``TaskManager`` with its own worker, which
still persists through ``job_store`` so jobs survive a reload and show up in
``GET /jobs``. The worker starts on first use, so upstream's startup code is
untouched.
"""

from __future__ import annotations

import asyncio
import uuid

from core.tasks import TaskManager

TASK_TYPE_PREFIX = "lingo."

task_manager = TaskManager()
_worker: asyncio.Task | None = None
_worker_loop: asyncio.AbstractEventLoop | None = None


def _ensure_worker() -> None:
    global _worker, _worker_loop
    loop = asyncio.get_running_loop()
    if _worker is not None and not _worker.done() and _worker_loop is loop:
        return
    if _worker_loop is not loop:
        # An asyncio.Queue belongs to the loop that first used it; a new loop
        # (test clients, a restarted server) needs a fresh one.
        task_manager.queue = None
    _worker_loop = loop
    _worker = loop.create_task(task_manager.worker(), name="lingo-task-worker")


async def submit(task_type: str, func, *args, meta: dict | None = None, **kwargs) -> str:
    """Queue ``func`` (an async generator of SSE frames) and return its task id."""
    _ensure_worker()
    task_id = f"lingo-{uuid.uuid4().hex[:16]}"
    await task_manager.add_task(
        task_id, TASK_TYPE_PREFIX + task_type, func, *args, meta=meta, **kwargs
    )
    return task_id


def active_count() -> int:
    return sum(
        1 for t in task_manager.active_tasks.values() if t["status"] in ("pending", "running")
    )
