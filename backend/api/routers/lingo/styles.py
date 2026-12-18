"""Reference feel: a voice's delivery learned from one recording (lingo.tts.style).

    POST   /lingo/tts/styles                          a recording in -> a style (clips, pace, pauses)
    GET    /lingo/tts/styles                          every style
    GET    /lingo/tts/styles/{style_id}               one style
    DELETE /lingo/tts/styles/{style_id}
    GET    /lingo/tts/styles/{style_id}/clips/{clip_id}/audio
    POST   /lingo/tts/styles/{style_id}/speak         plain text -> one take in that voice and delivery

Both the analysis (each clip's emotion) and speaking (each sentence's emotion)
use the director's model, so both answer the clone screen's Ollama error codes
when it isn't running.
"""

from __future__ import annotations

import base64
import json
import tempfile
import time
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from . import tts as _tts
from .tts import LINE_TIMEOUT_S, SPEAK_MAX_CHARS, _direction_header, _offline, require_director

router = APIRouter(prefix="/tts/styles")

#: Style line report header (base64 JSON); past this its lines are left out.
STYLE_HEADER_MAX = 24_000


class SpeakBody(BaseModel):
    text: str = Field(..., min_length=1, max_length=SPEAK_MAX_CHARS)
    engine: str | None = Field(None, max_length=64)
    language: str | None = Field(None, max_length=32)
    seed: int | None = Field(None, ge=0, le=2**31 - 1)
    # Stretch a line that came out faster or slower than its clip to the clip's pace.
    match_pace: bool = True


def _invalid(exc: Exception, status: int = 422) -> HTTPException:
    return HTTPException(status_code=status, detail=str(exc))


def _load(style_id: str) -> dict:
    from lingo.tts import style

    try:
        return style.load(style_id)
    except style.InvalidStyle as exc:
        raise _invalid(exc, 400) from exc
    except style.StyleNotFound as exc:
        raise _invalid(exc, 404) from exc


async def _transcribe(app, path: Path, filename: str, language: str | None) -> dict:
    """The app's own ``/transcribe`` (accurate mode: segment timings), in-process."""
    import httpx

    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 0))
    data = {"mode": "accurate"}
    if language:
        data["language"] = language
    with path.open("rb") as handle:
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1",
                                     timeout=LINE_TIMEOUT_S) as client:
            res = await client.post("/transcribe", data=data, files={"audio": (filename, handle)})
    if res.status_code != 200:
        try:
            detail = res.json().get("detail")
        except ValueError:
            detail = res.text[:300]
        raise HTTPException(status_code=res.status_code, detail=detail)
    return res.json()


@router.post("")
async def create_style(request: Request, audio: UploadFile = File(...), name: str = Form("", max_length=120),
                       language: str | None = Form(None, max_length=32)):
    """Learn a voice's delivery from one recording (8 s to 15 min; audio or video).

    The recording is transcribed, cut at its own pauses into clips, every clip
    gets the emotion of what it says, and its pace and pauses are measured.
    """
    from lingo.tts import director, style
    from services.ffmpeg_utils import find_ffmpeg

    state = await require_director()
    suffix = Path(audio.filename or "reference.wav").suffix[:10] or ".wav"
    with tempfile.TemporaryDirectory(prefix="lingo-style-") as work:
        source = Path(work) / f"reference{suffix}"
        size = 0
        with source.open("wb") as out:
            while chunk := await audio.read(1 << 20):
                size += len(chunk)
                if size > style.MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="The recording is larger than 300 MB.")
                out.write(chunk)
        try:
            samples, rate, source_rate = await run_in_threadpool(style.decode, source, find_ffmpeg())
        except style.InvalidStyle as exc:
            raise _invalid(exc) from exc
        transcript = await _transcribe(request.app, source, source.name, language)

    def work_out():
        llm = director.Ollama(state["model"])
        try:
            found = style.analyse(samples, rate, transcript, llm, name=name.strip() or (audio.filename or ""),
                                  source_rate=source_rate)
        finally:
            llm.release()  # free the GPU for speech
        return style.save(style.new_id(), found, samples, rate)

    try:
        stored = await run_in_threadpool(work_out)
    except director.ModelUnreachable as exc:
        raise _offline(state) from exc
    except style.InvalidStyle as exc:
        raise _invalid(exc) from exc
    return style.summary(stored)


@router.get("")
async def list_styles():
    from lingo.tts import style

    return {"styles": await run_in_threadpool(style.listing)}


@router.get("/{style_id}")
async def get_style(style_id: str):
    from lingo.tts import style

    return style.summary(_load(style_id))


@router.delete("/{style_id}")
async def delete_style(style_id: str):
    from lingo.tts import style

    try:
        gone = await run_in_threadpool(style.delete, style_id)
    except style.InvalidStyle as exc:
        raise _invalid(exc, 400) from exc
    if not gone:
        raise HTTPException(status_code=404, detail=f"There is no style {style_id}.")
    return {"deleted": style_id}


@router.get("/{style_id}/clips/{clip_id}/audio")
async def clip_audio(style_id: str, clip_id: str):
    from lingo.tts import style

    try:
        path = style.clip_path(style_id, clip_id)
    except style.InvalidStyle as exc:
        raise _invalid(exc, 400) from exc
    if not path.is_file():
        raise HTTPException(status_code=404, detail="This style has no such clip.")
    return FileResponse(path, media_type="audio/wav", filename=f"{style_id}_{clip_id}.wav")


def _style_header(spoken) -> str:
    report = {"lines": spoken.lines}
    encoded = base64.b64encode(json.dumps(report, ensure_ascii=False).encode("utf-8")).decode("ascii")
    if len(encoded) > STYLE_HEADER_MAX:
        encoded = base64.b64encode(json.dumps({"lines": []}).encode("utf-8")).decode("ascii")
    return encoded


@router.post("/{style_id}/speak")
async def speak_in_style(style_id: str, body: SpeakBody, request: Request):
    """Plain text spoken in the style's voice and delivery: one take in history.

    Answered like ``/generate`` (WAV body, X-Audio-* headers) plus
    ``X-Lingo-Direction`` (the directed lines) and ``X-Lingo-Style`` (base64
    JSON: each line's clip, its pace before and after, and its pause).
    """
    import torch
    from api.routers.generation import _finalize_generation
    from lingo.tts import director, style
    from lingo.tts import speak as directed
    from services.ffmpeg_utils import find_ffmpeg
    from services.model_acceptance import engine_blocked

    started = time.time()
    found = _load(style_id)
    engine = body.engine or style.DEFAULT_ENGINE
    if engine not in style.COPIES_DELIVERY:
        raise HTTPException(status_code=422, detail=(
            f"{engine} doesn't copy how its reference was spoken, only its voice. Use one of: "
            f"{', '.join(sorted(style.COPIES_DELIVERY))}."))
    if engine_blocked(engine):
        raise HTTPException(status_code=403, detail=f"Engine {engine!r} is not allowed for commercial use.")
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="There is no text to speak.")
    state = await require_director()
    numbers = "en" if (body.language or "").lower() in ("english", "en") else "hi"
    try:
        document = await run_in_threadpool(directed.direct, text, director.Ollama(state["model"]), numbers)
    except director.ModelUnreachable as exc:
        raise _offline(state) from exc

    ffmpeg = find_ffmpeg() if body.match_pace else None
    seed = directed._seed(body.seed)
    line_takes: list[str] = []
    try:
        spoken = await style.render(
            found, document, engine=engine, language=body.language, seed=seed,
            synthesize=_tts._bytes_synthesizer(request.app), match_pace=body.match_pace,
            stretch=style.ffmpeg_stretch(ffmpeg) if ffmpeg else None,
            stop=request.is_disconnected, take_ids=line_takes)
        _, meta = await _finalize_generation(
            torch.from_numpy(spoken.audio)[None], spoken.rate, text=spoken.text, history_mode="clone",
            ref_audio_path=None, language=body.language, instruct=None, resolved_profile_id=None,
            used_seed=seed, start_time=started, already_marked=True, wav_bits=16,
            include_wav_bytes=True, engine_id=engine,
        )
    except directed.RenderStopped as exc:
        raise HTTPException(status_code=499, detail=str(exc)) from exc
    except directed.RenderFailed as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        await run_in_threadpool(_tts._forget_line_takes, line_takes)
    wav = meta.pop("_wav_bytes")
    return Response(wav, media_type="audio/wav", headers={
        "X-Audio-Id": meta["id"], "X-Gen-Time": str(meta["gen_time"]),
        "X-Audio-Path": meta["filename"], "X-Seed": str(seed),
        "X-Audio-Duration": str(meta["duration"]),
        "X-Lingo-Direction": _direction_header(document),
        "X-Lingo-Style": _style_header(spoken),
    })
