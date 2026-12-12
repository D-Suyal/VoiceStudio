"""Lingo's quality checks: which models are installed, and installing them."""

from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter

from . import _jobs

router = APIRouter(prefix="/eval")


@router.get("/status")
async def scorer_status():
    from lingo.eval import scorers

    return await asyncio.to_thread(scorers.status)


@router.post("/install")
async def install_scorers():
    """Download Whisper large-v3, WeSpeaker and DNSMOS at their pinned versions."""
    from lingo.eval import scorers

    async def job():
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def progress(name: str) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, name)

        task = asyncio.ensure_future(asyncio.to_thread(scorers.install, progress))
        while not task.done() or not queue.empty():
            try:
                name = await asyncio.wait_for(queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            yield f"data: {json.dumps({'type': 'progress', 'stage': 'downloading', 'model': name})}\n\n"
        try:
            result = await task
        except Exception as exc:  # noqa: BLE001 — reported to the job
            event = {"type": "error", "error_code": "lingo_install_failed", "reason": f"{type(exc).__name__}: {exc}"}
        else:
            event = {"type": "done", **result}
        yield f"data: {json.dumps(event)}\n\n"

    task_id = await _jobs.submit("install_quality_checks", job, meta={})
    return {"task_id": task_id}
