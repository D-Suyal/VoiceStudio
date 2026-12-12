"""Per-emotion reference clips for a voice (used by IndicF5 and MOSS-TTS)."""

from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

router = APIRouter(prefix="/voices")


def _refs():
    from lingo.tts import emotion_refs

    return emotion_refs


@router.get("/{voice_id}/emotion-refs")
async def list_emotion_refs(voice_id: str):
    refs = _refs()
    try:
        return {"voice_id": voice_id, "clips": await run_in_threadpool(refs.listing, voice_id)}
    except refs.InvalidClip as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.put("/{voice_id}/emotion-refs/{emotion}")
async def put_emotion_ref(
    voice_id: str,
    emotion: str,
    audio: UploadFile = File(...),
    transcript: str = Form(..., max_length=2000),
):
    refs = _refs()
    data = await audio.read(refs.MAX_BYTES + 1)
    try:
        return await run_in_threadpool(refs.save, voice_id, emotion, data, transcript)
    except refs.InvalidClip as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.delete("/{voice_id}/emotion-refs/{emotion}")
async def delete_emotion_ref(voice_id: str, emotion: str):
    refs = _refs()
    try:
        removed = await run_in_threadpool(refs.delete, voice_id, emotion)
    except refs.InvalidClip as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not removed:
        raise HTTPException(status_code=404, detail="No clip for that emotion.")
    return {"deleted": True}
