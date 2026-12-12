"""Progress streams and cancellation for Lingo jobs.

Same contract as ``/tasks/stream`` and ``/tasks/cancel`` (dub_export.py), but
against Lingo's own task manager, whose live jobs the global routes cannot see.
"""

from __future__ import annotations

import asyncio

from core.tasks import closing_event
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from . import _jobs

router = APIRouter()

#: Longest quiet spell before the stream writes a keepalive comment, so idle
#: proxies and webviews keep a silent long job's stream open.
TASK_STREAM_KEEPALIVE_S = 15.0


def _lingo_task_or_404(task_id: str):
    from core import job_store

    live = _jobs.task_manager.active_tasks.get(task_id)
    row = job_store.get(task_id)
    if not live and not (row and str(row.get("type", "")).startswith(_jobs.TASK_TYPE_PREFIX)):
        raise HTTPException(status_code=404, detail="No such Lingo task.")
    return live, row


@router.get("/tasks/stream/{task_id}")
async def stream_task(task_id: str, after_seq: int = 0):
    """Replay persisted events after ``after_seq``, then follow live updates."""
    from core import job_store

    live, row = _lingo_task_or_404(task_id)

    async def _reader():
        try:
            persisted = job_store.events_since(task_id, after_seq=after_seq)
        except Exception:
            persisted = []
        for evt in persisted:
            yield evt["payload"]
        if not live:
            closing = closing_event(row)
            if closing is not None:
                yield closing
            return
        if live["status"] in ("done", "failed", "cancelled"):
            return
        q: asyncio.Queue = asyncio.Queue()
        await _jobs.task_manager.add_listener(task_id, q)
        try:
            while True:
                try:
                    evt = await asyncio.wait_for(q.get(), timeout=TASK_STREAM_KEEPALIVE_S)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if evt is None:
                    break
                yield evt
        finally:
            await _jobs.task_manager.remove_listener(task_id, q)

    return StreamingResponse(
        _reader(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


@router.post("/tasks/cancel/{task_id}")
async def cancel_task(task_id: str):
    if not _jobs.task_manager.cancel_task(task_id):
        raise HTTPException(status_code=404, detail="Lingo task not found or already finished.")
    return {"cancelled": True, "task_id": task_id}
