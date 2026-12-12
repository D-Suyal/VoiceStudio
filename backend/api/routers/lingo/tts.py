"""Script generation: validate a script, run it, read back its takes."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

from core import lingo_policy
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from . import _jobs

router = APIRouter(prefix="/tts")

_SCRIPT_ID = re.compile(r"^scr_\d{4,}$")
_LINE_ID = re.compile(r"^l\d{2,}$")
#: Longest single-line render the runner waits for.
LINE_TIMEOUT_S = 900.0


class ScriptBody(BaseModel):
    script: dict[str, Any]
    # The engine the script is for: one that reads only Indian scripts also
    # gets the English words whose Devanagari spelling nobody reviewed yet.
    engine: str | None = Field(None, max_length=64)


class RunBody(BaseModel):
    script: dict[str, Any]
    engine: str | None = Field(None, max_length=64)
    profile_id: str | None = Field(None, max_length=128)
    line_ids: list[str] = Field(default_factory=list, max_length=2000)
    # Best of this many takes per line; None: 3 when the quality checks are
    # installed, else 1 (lingo.tts.runner).
    takes: int | None = Field(None, ge=1, le=5)


def _problems(document: dict) -> list[str]:
    from lingo.tts import script

    return [str(p) for p in script.problems(document)]


@router.post("/scripts/validate")
async def validate_script(body: ScriptBody):
    found = _problems(body.script)
    result: dict[str, Any] = {"ok": not found, "problems": found}
    from lingo.tts import hinglish

    if not found and body.engine in hinglish.ENGINES:
        result["unreviewed_words"] = await run_in_threadpool(_unreviewed_words, body.script)
    return result


def _unreviewed_words(document: dict) -> list[dict]:
    from lingo.tts import hinglish, runner, script
    from services.text_normalization import normalize_text

    parsed = script.parse(document)
    out = []
    for line in parsed.lines:
        spoken = runner.spoken_text(parsed, line, normalize_text)
        for entry in hinglish.unreviewed(spoken):
            out.append({"line_id": line.id, "word": entry["word"], "spelling": entry["spelling"],
                        "source": entry["source"]})
    return out


def _synthesizer(app):
    """Send one ``/generate`` request through the app in-process, as loopback."""
    import httpx

    from lingo.tts.runner import LineFailed

    async def synthesize(form: dict, files: dict | None):
        uploads = None
        handles = []
        try:
            if files:
                uploads = {}
                for field, path in files.items():
                    handle = open(path, "rb")  # noqa: SIM115 — closed below
                    handles.append(handle)
                    uploads[field] = (Path(path).name, handle, "audio/wav")
            transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 0))
            async with httpx.AsyncClient(
                transport=transport, base_url="http://127.0.0.1", timeout=LINE_TIMEOUT_S
            ) as client:
                res = await client.post("/generate", data=form, files=uploads)
        finally:
            for handle in handles:
                handle.close()
        if res.status_code != 200:
            try:
                detail = res.json().get("detail")
            except ValueError:
                detail = res.text[:300]
            raise LineFailed(f"{res.status_code}: {detail}")
        return res.content, dict(res.headers)

    return synthesize


def _master():
    """Mastering with the app's ffmpeg; refuses the run when there is none."""
    from lingo.tts import mastering
    from services.ffmpeg_utils import find_ffmpeg

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise HTTPException(
            status_code=503,
            detail="ffmpeg is not installed. Install it from Settings → Audio tools, then retry.",
        )
    return lambda raw, target: mastering.master(ffmpeg, raw, target).as_dict()


#: Takes per line when the request doesn't say and the quality checks are installed.
DEFAULT_TAKES = 3


def _scorer(normalize):
    """Scores one take for best-of-N; the voice target comes from its adapter."""
    from lingo.eval import scorers
    from lingo.train import registry, voxcpm_lora

    voices: dict[str, scorers.Voice | None] = {}
    shared = scorers.get(normalize)

    def score(path, spoken: str, emotion: str, adapter: str | None) -> dict:
        voice = None
        if adapter:
            if adapter not in voices:
                try:
                    folder, _ = registry.card_of(adapter)
                    voices[adapter] = voxcpm_lora.load_voice(folder / "voice.json")
                except (registry.InvalidAdapter, OSError, ValueError):
                    voices[adapter] = None
            voice = voices[adapter]
        return shared.score(path, spoken, emotion=emotion, voice=voice)

    return score


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


@router.post("/scripts/run")
async def run_script(body: RunBody, request: Request):
    from lingo.tts import runner, script
    from services.model_acceptance import engine_blocked
    from services.text_normalization import normalize_text

    found = _problems(body.script)
    if found:
        raise HTTPException(status_code=422, detail={"problems": found})
    engine = body.engine or lingo_policy.default_tts_engine()
    if engine_blocked(engine):
        raise HTTPException(status_code=403, detail=f"Engine {engine!r} is not allowed for commercial use.")
    from lingo.eval import scorers

    ready = await asyncio.to_thread(lambda: scorers.status()["ready"])
    takes = body.takes or (DEFAULT_TAKES if ready else 1)
    if takes > 1 and not ready:
        raise HTTPException(status_code=409, detail="Best-of-N needs Lingo's quality checks; install them "
                                                    "(POST /lingo/eval/install) or send takes: 1.")
    run_request = runner.RunRequest(
        script=script.parse(body.script),
        engine=engine,
        profile_id=body.profile_id,
        line_ids=tuple(body.line_ids),
        takes=takes,
    )
    try:
        lines = runner.selected_lines(run_request)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    synthesize = _synthesizer(request.app)
    master = _master()
    score = _scorer(normalize_text) if takes > 1 else None

    async def job():
        try:
            async for event in runner.run(run_request, synthesize, normalize_text, master, score):
                yield _sse(event)
        finally:
            if score is not None:
                await asyncio.to_thread(scorers.release)

    task_id = await _jobs.submit(
        "tts_script", job,
        meta={"script_id": run_request.script.id, "engine": engine, "lines": len(lines)},
    )
    return {"task_id": task_id, "engine": engine, "lines": [line.id for line in lines], "takes": takes}


@router.get("/scripts/{script_id}/outputs")
async def script_outputs(script_id: str):
    if not _SCRIPT_ID.fullmatch(script_id):
        raise HTTPException(status_code=400, detail="Invalid script id")
    from lingo.tts import runner

    return {"script_id": script_id, "lines": runner.outputs(script_id)}


@router.get("/scripts/{script_id}/lines/{line_id}/audio")
async def line_audio(script_id: str, line_id: str):
    if not (_SCRIPT_ID.fullmatch(script_id) and _LINE_ID.fullmatch(line_id)):
        raise HTTPException(status_code=400, detail="Invalid script or line id")
    from lingo.tts import runner

    path = runner.line_dir(script_id, line_id) / "audio.wav"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="This line has not been generated yet.")
    return FileResponse(path, media_type="audio/wav", filename=f"{script_id}_{line_id}.wav")
