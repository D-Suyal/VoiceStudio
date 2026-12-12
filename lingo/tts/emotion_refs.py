"""Per-emotion reference clips of a voice.

Engines without an emotion control (IndicF5, MOSS-TTS) take their delivery
from the reference clip, so each voice keeps one clip per emotion:
``<DATA_DIR>/lingo/voices/<voice_id>/<emotion>.wav``, indexed in lingo.db.
The runner falls back to the voice's neutral clip, then to the profile's own
reference.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from lingo.core import db, paths, taxonomy

VOICE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MIN_SECONDS = 3.0
MAX_SECONDS = 30.0
MAX_BYTES = 25 * 1024 * 1024


class InvalidClip(ValueError):
    pass


def _check_ids(voice_id: str, emotion: str) -> None:
    if not VOICE_ID.fullmatch(voice_id or ""):
        raise InvalidClip("Invalid voice id.")
    if emotion not in taxonomy.emotion_ids():
        raise InvalidClip(f"Unknown emotion {emotion!r}.")


def clip_path(voice_id: str, emotion: str) -> Path:
    _check_ids(voice_id, emotion)
    return paths.data_dir() / "voices" / voice_id / f"{emotion}.wav"


def save(voice_id: str, emotion: str, audio: bytes, transcript: str) -> dict:
    """Store (or replace) the clip after checking it is real, usable audio."""
    import io

    import soundfile as sf

    target = clip_path(voice_id, emotion)
    if len(audio) > MAX_BYTES:
        raise InvalidClip("Clip is larger than 25 MB.")
    try:
        info = sf.info(io.BytesIO(audio))
    except Exception as exc:  # noqa: BLE001 — any decode failure means "not audio"
        raise InvalidClip("Clip is not a readable WAV/FLAC file.") from exc
    if not MIN_SECONDS <= info.duration <= MAX_SECONDS:
        raise InvalidClip(f"Clip must be {MIN_SECONDS:g}–{MAX_SECONDS:g} seconds long (got {info.duration:.1f}).")
    transcript = (transcript or "").strip()
    if not transcript:
        raise InvalidClip("A transcript of the clip is required.")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".part")
    tmp.write_bytes(audio)
    os.replace(tmp, target)
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO emotion_refs (voice_id, emotion, audio_path, transcript, created_at) "
            "VALUES (?, ?, ?, ?, ?) ON CONFLICT(voice_id, emotion) DO UPDATE SET "
            "audio_path = excluded.audio_path, transcript = excluded.transcript, "
            "created_at = excluded.created_at",
            (voice_id, emotion, str(target), transcript, db.now()),
        )
    return {"voice_id": voice_id, "emotion": emotion, "duration_s": round(info.duration, 2),
            "sample_rate": info.samplerate, "transcript": transcript}


def listing(voice_id: str) -> list[dict]:
    if not VOICE_ID.fullmatch(voice_id or ""):
        raise InvalidClip("Invalid voice id.")
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT emotion, transcript, created_at, audio_path FROM emotion_refs "
            "WHERE voice_id = ? ORDER BY emotion",
            (voice_id,),
        ).fetchall()
    return [
        {"emotion": r["emotion"], "transcript": r["transcript"], "created_at": r["created_at"],
         "present": Path(r["audio_path"]).is_file()}
        for r in rows
    ]


def delete(voice_id: str, emotion: str) -> bool:
    target = clip_path(voice_id, emotion)
    with db.connect() as conn:
        gone = conn.execute(
            "DELETE FROM emotion_refs WHERE voice_id = ? AND emotion = ?", (voice_id, emotion)
        ).rowcount
    target.unlink(missing_ok=True)
    return bool(gone)
