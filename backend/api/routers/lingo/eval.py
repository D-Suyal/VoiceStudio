"""Lingo's quality checks: which models are installed, and installing them."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from fastapi import APIRouter, Body, HTTPException, Request
from pydantic import BaseModel, Field

from . import _jobs

router = APIRouter(prefix="/eval")


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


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


# ── Listening-test bake-off (docs/lingo/listening-test.md) ───────────────────

class BakeoffBody(BaseModel):
    # The voice every engine clones. Ignored when resuming a run.
    profile_id: str | None = Field(None, max_length=128)
    engines: list[str] = Field(default_factory=list, max_length=8)
    line_ids: list[str] = Field(default_factory=list, max_length=200)
    # Continue this run: generate and score only what it is missing.
    run_id: str | None = Field(None, max_length=32)


def _reference_clips(profile_id: str) -> list[Path]:
    """The voice's own clip plus its emotion clips: what its takes should sound like."""
    from core.config import VOICES_DIR
    from core.db import db_conn
    from lingo.core import db as lingo_db

    with db_conn() as conn:
        row = conn.execute(
            "SELECT ref_audio_path, locked_audio_path FROM voice_profiles WHERE id = ?", (profile_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"No voice profile {profile_id!r}.")
    root = Path(os.path.realpath(VOICES_DIR))
    clips = []
    for name in (row["locked_audio_path"], row["ref_audio_path"]):
        if name and os.path.basename(name) == name:
            path = Path(os.path.realpath(root / name))
            if path.parent == root and path.is_file():
                clips.append(path)
                break
    with lingo_db.connect() as conn:
        refs = conn.execute("SELECT audio_path FROM emotion_refs WHERE voice_id = ?", (profile_id,)).fetchall()
    clips += [Path(r["audio_path"]) for r in refs if Path(r["audio_path"]).is_file()]
    if not clips:
        raise HTTPException(status_code=422, detail="This voice has no reference clip to clone.")
    return clips


@router.post("/bakeoff")
async def start_bakeoff(body: BakeoffBody, request: Request):
    """Every engine reads the listening-test lines in one voice; each take is scored."""
    from lingo.eval import bakeoff, scorers
    from services.model_acceptance import engine_blocked
    from services.text_normalization import normalize_text
    from services.tts_backend import _REGISTRY

    from .tts import _master, _synthesizer

    try:
        if body.run_id:
            run = bakeoff.load(body.run_id)
        else:
            if not body.profile_id:
                raise HTTPException(status_code=422, detail="Name the voice: profile_id.")
            run = None
    except bakeoff.UnknownRun as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    engines = run.engines if run else (body.engines or bakeoff.line_set()["engines"])
    unknown = [e for e in engines if e not in _REGISTRY]
    if unknown:
        raise HTTPException(status_code=422, detail=f"Unknown engines: {', '.join(unknown)}")
    blocked = [e for e in engines if engine_blocked(e)]
    if blocked:
        raise HTTPException(status_code=403, detail=f"Not allowed for commercial use: {', '.join(blocked)}")
    if not (await asyncio.to_thread(scorers.status))["ready"]:
        raise HTTPException(status_code=409, detail="The listening test scores every take; install Lingo's "
                                                    "quality checks first (POST /lingo/eval/install).")
    clips = await asyncio.to_thread(_reference_clips, run.profile_id if run else body.profile_id)
    if run is None:
        try:
            run = bakeoff.create(body.profile_id, engines, body.line_ids)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    synthesize = _synthesizer(request.app)
    master = _master()

    async def job():
        from services import model_lifecycle

        async for event in bakeoff.generate(run, synthesize, normalize_text, master):
            yield _sse({**event, "run_id": run.run_id})
        # Free the last engine: the scoring models need the GPU memory.
        await model_lifecycle.unload_all()
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        scorer = scorers.get(normalize_text)

        def progress(event: dict) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, event)

        task = asyncio.ensure_future(asyncio.to_thread(bakeoff.score_run, run, scorer, clips, progress))
        try:
            while not task.done() or not queue.empty():
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                yield _sse({**event, "run_id": run.run_id})
            await task
            summary = await asyncio.to_thread(bakeoff.write_report, run)
        except Exception as exc:  # noqa: BLE001 — reported to the job
            yield _sse({"type": "error", "error_code": "lingo_bakeoff_failed", "run_id": run.run_id,
                        "reason": f"{type(exc).__name__}: {exc}"})
            return
        finally:
            await asyncio.to_thread(scorers.release)
        yield _sse({"type": "done", "run_id": run.run_id, "report": str(run.folder / "report.md"),
                    "leader": summary["overall"]["leader"], "overall": summary["overall"]["engines"]})

    task_id = await _jobs.submit("bakeoff", job, meta={"run_id": run.run_id, "engines": list(run.engines)})
    return {"task_id": task_id, "run_id": run.run_id, "engines": list(run.engines),
            "lines": len(run.line_ids), "folder": str(run.folder)}


@router.get("/bakeoff")
async def list_bakeoffs():
    from lingo.eval import bakeoff

    return {"runs": await asyncio.to_thread(bakeoff.runs)}


@router.get("/bakeoff/{run_id}")
async def bakeoff_summary(run_id: str):
    from lingo.eval import bakeoff

    try:
        run = bakeoff.load(run_id)
    except bakeoff.UnknownRun as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return await asyncio.to_thread(bakeoff.summarize, run)


def _run_or_404(run_id: str):
    from lingo.eval import bakeoff

    try:
        return bakeoff.load(run_id)
    except bakeoff.UnknownRun as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/bakeoff/{run_id}/pack")
async def build_rating_pack(run_id: str):
    """The listeners' blind rating pack: a folder that opens in any browser, offline."""
    from lingo.eval import rating_pack

    run = _run_or_404(run_id)
    reference = (await asyncio.to_thread(_reference_clips, run.profile_id))[0]
    try:
        folder = await asyncio.to_thread(rating_pack.build, run, reference)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    key = await asyncio.to_thread(rating_pack.load_key, run)
    return {"run_id": run.run_id, "pack_id": key["pack_id"], "folder": str(folder),
            "takes": len(key["takes"])}


@router.post("/bakeoff/{run_id}/ratings")
async def import_ratings(run_id: str, results: dict = Body(...), replace: bool = False):
    """Keep one listener's returned ratings file and refresh the run's report."""
    from lingo.eval import bakeoff, rating_pack

    run = _run_or_404(run_id)
    try:
        imported = await asyncio.to_thread(rating_pack.import_results, run, results, replace=replace)
    except rating_pack.InvalidResults as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    await asyncio.to_thread(bakeoff.write_report, run)
    return {**imported, "report": str(run.folder / "report.md")}
