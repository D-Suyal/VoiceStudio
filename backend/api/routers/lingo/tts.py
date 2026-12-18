"""Script generation: direct plain text, validate a script, run it, read back its takes."""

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


class DirectBody(BaseModel):
    text: str = Field(..., min_length=1, max_length=200_000)
    title: str = Field("", max_length=200)
    script_id: str | None = Field(None, pattern=r"^scr_\d{4,}$")
    numbers: str = Field("hi", pattern="^(hi|en)$")
    # False: rules only, no language model.
    use_model: bool = True
    model: str | None = Field(None, max_length=128)


def _problems(document: dict) -> list[str]:
    from lingo.tts import script

    return [str(p) for p in script.problems(document)]


@router.post("/direct")
async def direct_text(body: DirectBody):
    """Plain text -> a script with punctuation, emotions and pauses (lingo.tts.director)."""
    from lingo.tts import director

    def work():
        llm = director.Ollama(body.model) if body.use_model else None
        try:
            return director.script(body.text, llm, script_id=body.script_id, title=body.title,
                                   numbers=body.numbers)
        finally:
            if llm is not None:
                llm.release()

    try:
        document = await run_in_threadpool(work)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"script": document, "problems": _problems(document)}


# ── The app's Voice Cloning screen: "Auto pauses & emotion" ─────────────────

#: Error codes the clone screen acts on: the first opens "Turn on Ollama and try again".
OLLAMA_OFFLINE = "ollama_offline"
OLLAMA_MODEL_MISSING = "ollama_model_missing"
OLLAMA_NOT_INSTALLED = "ollama_not_installed"
OLLAMA_CANNOT_START = "ollama_cannot_start"
#: Longest text one directed take accepts (the clone editor's own limit is far below).
SPEAK_MAX_CHARS = 20_000
#: Directed text and emotions ride back in a header; past this they're left out.
DIRECTION_HEADER_MAX = 24_000


def _director_error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


def _offline(state: dict) -> HTTPException:
    return _director_error(
        503, OLLAMA_OFFLINE,
        f"Auto pauses & emotion needs Ollama, and it isn't running at {state['url']}.")


async def require_director() -> dict:
    """Ollama's status when it runs with its model; else the error the app turns into its popup."""
    from lingo.tts import ollama_service

    state = await run_in_threadpool(ollama_service.status)
    if not state["running"]:
        raise _offline(state)
    if not state["model_present"]:
        raise _director_error(
            503, OLLAMA_MODEL_MISSING,
            f"Ollama doesn't have {state['model']} yet. Run `ollama pull {state['model']}`, then try again.")
    return state


@router.get("/director/status")
async def director_status():
    """Whether the director's model (Ollama) is running and has its model."""
    from lingo.tts import ollama_service

    return await run_in_threadpool(ollama_service.status)


@router.post("/director/start")
async def director_start():
    """Start the local Ollama if it isn't running; its status once it answers."""
    from lingo.tts import ollama_service

    try:
        return await run_in_threadpool(ollama_service.start)
    except ollama_service.NotInstalled as exc:
        raise _director_error(404, OLLAMA_NOT_INSTALLED, str(exc)) from exc
    except ollama_service.CannotStart as exc:
        raise _director_error(503, OLLAMA_CANNOT_START, str(exc)) from exc


def _bytes_synthesizer(app):
    """``/generate`` in-process with uploads given as bytes (the screen's own clip)."""
    import httpx

    async def synthesize(form: dict, uploads: dict):
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 0))
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1", timeout=LINE_TIMEOUT_S
        ) as client:
            res = await client.post("/generate", data=form, files=uploads or None)
        if res.status_code != 200:
            try:
                detail = res.json().get("detail")
            except ValueError:
                detail = res.text[:300]
            raise HTTPException(status_code=res.status_code, detail=detail)
        return res.content, dict(res.headers)

    return synthesize


def _direction_header(document: dict) -> str:
    import base64

    summary = {"source": document["direction"]["source"],
               "lines": [{"text": line["text"], "emotion": line["emotion"],
                          "intensity": line["intensity"], "pause_after_ms": line["pause_after_ms"]}
                         for line in document["lines"]]}
    encoded = base64.b64encode(json.dumps(summary, ensure_ascii=False).encode("utf-8")).decode("ascii")
    if len(encoded) > DIRECTION_HEADER_MAX:
        summary["lines"] = []
        encoded = base64.b64encode(json.dumps(summary).encode("utf-8")).decode("ascii")
    return encoded


def _forget_line_takes(ids: list[str]) -> None:
    """The per-line takes leave history once they're joined (or the take failed)."""
    from api.routers.generation import delete_single_history

    for take_id in ids:
        try:
            delete_single_history(take_id)
        except Exception:  # noqa: BLE001 — cleanup must never fail the take
            pass


@router.post("/speak")
async def speak(request: Request):
    """The clone screen's ``/generate`` form, directed: plain text in, one take with its pauses.

    The director punctuates the text (without changing a word), and
    ``/generate`` speaks the directed text in one take with the form's own
    voice and settings, as if the punctuation had been typed. Pauses the engine
    adds mid-phrase are then shortened, over the saved take too. Answered exactly
    like ``/generate`` (body and X-* headers) plus ``X-Lingo-Direction`` (base64
    JSON of the directed sentences).
    """
    from fastapi.responses import Response
    from lingo.tts import director
    from lingo.tts import speak as directed
    from starlette.datastructures import UploadFile

    form = await request.form()
    fields: dict[str, str] = {}
    uploads: dict = {}
    for key, value in form.multi_items():
        if isinstance(value, UploadFile):
            uploads[key] = (value.filename or key, await value.read(), value.content_type or "audio/wav")
        else:
            fields[key] = value
    text = (fields.get("text") or "").strip()
    if not text:
        raise HTTPException(status_code=422, detail="There is no text to speak.")
    if len(text) > SPEAK_MAX_CHARS:
        raise HTTPException(status_code=422, detail=f"Auto pauses & emotion takes up to {SPEAK_MAX_CHARS} characters.")

    state = await require_director()
    language = (fields.get("language") or "").lower()
    numbers = "en" if language in ("english", "en") else "hi"
    try:
        document = await run_in_threadpool(directed.direct, text, director.Ollama(state["model"]), numbers)
    except director.ModelUnreachable as exc:
        raise _offline(state) from exc

    engine = fields.get("engine") or _active_engine()
    take_form = directed.one_take_form(document, fields, engine)
    audio, headers = await _bytes_synthesizer(request.app)(take_form, uploads)
    passed = {k: v for k, v in headers.items() if k.lower().startswith("x-")}
    audio, duration = await run_in_threadpool(
        _without_stray_pauses, audio, take_form["text"], _header(passed, "X-Audio-Path"))
    if duration is not None:
        passed = {k: v for k, v in passed.items() if k.lower() != "x-audio-duration"}
        passed["X-Audio-Duration"] = str(duration)
    passed["X-Lingo-Direction"] = _direction_header(document)
    return Response(audio, media_type=headers.get("content-type", "audio/wav"), headers=passed)


def _header(headers: dict, name: str) -> str | None:
    return next((v for k, v in headers.items() if k.lower() == name.lower()), None)


def _without_stray_pauses(audio: bytes, text: str, filename: str | None) -> tuple[bytes, float | None]:
    """The take with its stray pauses shortened (``lingo.tts.pauses``), saved over itself.

    Returns the WAV to answer with and its new length in seconds. The take
    comes back untouched (length None) when it has no stray pause, can't be
    read, or its saved copy can't be replaced: what plays always matches
    what history keeps.
    """
    import io
    import os

    import soundfile as sf
    from core.config import OUTPUTS_DIR
    from core.db import db_conn
    from core.path_security import contained_join
    from lingo.tts import pauses

    try:
        subtype = sf.info(io.BytesIO(audio)).subtype
        samples, rate = sf.read(io.BytesIO(audio), dtype="float32")
    except Exception:  # noqa: BLE001 — not a WAV this can read: leave it as it is
        return audio, None
    tidied, found = pauses.tidy(samples, rate, text)
    if not found:
        return audio, None
    out = io.BytesIO()
    sf.write(out, tidied, rate, subtype=subtype, format="WAV")
    wav = out.getvalue()
    duration = round(len(tidied) / rate, 2)
    path = contained_join(OUTPUTS_DIR, filename) if filename else None
    if path and os.path.isfile(path):
        partial = path + ".tidy"
        try:
            Path(partial).write_bytes(wav)
            os.replace(partial, path)
        except OSError:
            Path(partial).unlink(missing_ok=True)
            return audio, None
        try:
            with db_conn() as conn:
                conn.execute("UPDATE generation_history SET duration_seconds = ? WHERE audio_path = ?",
                             (duration, filename))
        except Exception:  # noqa: BLE001 — the length shown in history is cosmetic
            pass
    return wav, duration


def _active_engine() -> str | None:
    """The engine ``/generate`` uses when the form names none."""
    try:
        from services.tts_backend import active_backend_id

        return active_backend_id()
    except Exception:  # noqa: BLE001 — unknown: no script conversion; /generate still decides
        return None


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
    from services.model_acceptance import engine_blocked, engine_test_only
    from services.text_normalization import normalize_text

    found = _problems(body.script)
    if found:
        raise HTTPException(status_code=422, detail={"problems": found})
    engine = body.engine or lingo_policy.default_tts_engine()
    if engine_blocked(engine):
        raise HTTPException(status_code=403, detail=f"Engine {engine!r} is not allowed for commercial use.")
    if engine_test_only(engine):
        # A script run makes lesson audio that ships: a comparison-only model never may.
        raise HTTPException(status_code=403, detail=(
            f"Engine {engine!r} is open on this computer for comparisons only; "
            "lesson audio needs an engine licensed for commercial use."))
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

    # A directed script (pauses planned) run in full is joined into one passage.
    join = not body.line_ids and any(line.pause_after_ms is not None for line in run_request.script.lines)

    async def job():
        try:
            async for event in runner.run(run_request, synthesize, normalize_text, master, score):
                if join and event.get("type") == "done" and not event.get("failed"):
                    yield _sse(event)
                    yield _sse(await _passage_event(run_request.script))
                    continue
                yield _sse(event)
        finally:
            if score is not None:
                await asyncio.to_thread(scorers.release)

    task_id = await _jobs.submit(
        "tts_script", job,
        meta={"script_id": run_request.script.id, "engine": engine, "lines": len(lines)},
    )
    return {"task_id": task_id, "engine": engine, "lines": [line.id for line in lines], "takes": takes}


async def _passage_event(parsed) -> dict:
    from lingo.tts import assemble

    try:
        report = await asyncio.to_thread(assemble.assemble, parsed)
    except assemble.AssemblyFailed as exc:
        return {"type": "passage_failed", "script_id": parsed.id, "reason": str(exc)}
    return {"type": "passage", **report}


@router.post("/scripts/assemble")
async def assemble_script(body: ScriptBody):
    """Join the script's generated lines into passage.wav again, e.g. after redoing a line."""
    from lingo.tts import assemble, script

    found = _problems(body.script)
    if found:
        raise HTTPException(status_code=422, detail={"problems": found})
    parsed = script.parse(body.script)
    try:
        return await asyncio.to_thread(assemble.assemble, parsed)
    except assemble.AssemblyFailed as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/scripts/{script_id}/passage")
async def passage_audio(script_id: str):
    if not _SCRIPT_ID.fullmatch(script_id):
        raise HTTPException(status_code=400, detail="Invalid script id")
    from lingo.tts import assemble

    path = assemble.passage_path(script_id)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="This script's passage has not been joined yet.")
    return FileResponse(path, media_type="audio/wav", filename=f"{script_id}_passage.wav")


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
