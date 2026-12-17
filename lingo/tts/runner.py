"""Script runner: one take per script line, with its emotion and seed.

Each line goes through VoiceStudio's own ``/generate`` (the caller injects
``synthesize``), so every engine, voice profile and the commercial-only gate
behave exactly as in the app. Results are copied into Lingo's outputs folder,
because the app's history keeps only its latest takes:

    <DATA_DIR>/lingo/outputs/<script_id>/<line_id>/raw.wav     engine output
    <DATA_DIR>/lingo/outputs/<script_id>/<line_id>/audio.wav   mastered take
    <DATA_DIR>/lingo/outputs/<script_id>/<line_id>/meta.json

``audio.wav`` is mastered to −16 LUFS / −1 dBTP at 48 kHz 24-bit
(``lingo.tts.mastering``); its measured loudness is recorded in ``meta.json``.

Best of several takes: with ``takes`` above 1 and the quality checks
installed, each line is generated that many times with different seeds, every
take is scored (``lingo.eval``: words, sanity, voice, emotion movement,
sound) and the best one is kept. All takes stay in ``takes/`` with their
scores in ``meta.json``. Drawing a few takes and keeping the one the checks
like best removes most failed takes (arXiv 2606.18323).
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from lingo.core import db, paths
from lingo.tts import emotion as emotion_map
from lingo.tts import hinglish
from lingo.tts.script import Line, Script

#: Spoken language sent to the engine. Hinglish is Hindi with English words.
ENGINE_LANGUAGE = "Hindi"
#: Raw engine output; mastering happens afterwards (lingo.tts.mastering).
EFFECT_PRESET = "raw"
WAV_BITS = "24"
#: Emotion methods that can carry a passage's emotions without per-emotion
#: clips, so the whole passage is spoken from one clip. "emotion_reference"
#: engines have no other way to show an emotion and keep their clips.
ONE_VOICE_METHODS = ("instruct", "exaggeration")

Synthesize = Callable[[dict, dict | None], Awaitable[tuple[bytes, dict]]]
#: (take, spoken text, emotion, adapter id or None) -> lingo.eval scores; blocking.
Score = Callable[[Path, str, str, "str | None"], dict]
#: Most takes per line best-of-N draws.
MAX_TAKES = 5
Normalize = Callable[[str, str], str]
#: (raw take, mastered take) -> loudness report dict; blocking, run in a thread.
Master = Callable[[Path, Path], dict]


@dataclass(frozen=True)
class RunRequest:
    script: Script
    engine: str
    profile_id: str | None = None
    line_ids: tuple[str, ...] = ()  # empty: every line
    takes: int = 1  # best of this many takes per line (needs a scorer)
    #: Where the lines' folders go instead of ``outputs/<script_id>/``. The
    #: listening test gives each engine its own folder for the same script.
    root: Path | None = None


class LineFailed(RuntimeError):
    pass


def line_dir(script_id: str, line_id: str) -> Path:
    return paths.outputs_dir() / script_id / line_id


def _folder(request: RunRequest, line: Line) -> Path:
    if request.root is not None:
        return request.root / line.id
    return line_dir(request.script.id, line.id)


def selected_lines(request: RunRequest) -> list[Line]:
    if not request.line_ids:
        return list(request.script.lines)
    wanted = set(request.line_ids)
    unknown = wanted - {line.id for line in request.script.lines}
    if unknown:
        raise ValueError(f"Unknown line ids: {', '.join(sorted(unknown))}")
    return [line for line in request.script.lines if line.id in wanted]


def _emotion_reference(
    voice: str | None, emotion: str, *, neutral_fallback: bool = True
) -> tuple[str, str] | None:
    """The voice's clip in ``emotion``, else (optionally) its neutral clip."""
    if not voice:
        return None
    wanted_emotions = (emotion, "neutral") if neutral_fallback else (emotion,)
    with db.connect() as conn:
        for wanted in wanted_emotions:
            row = conn.execute(
                "SELECT audio_path, transcript FROM emotion_refs WHERE voice_id = ? AND emotion = ?",
                (voice, wanted),
            ).fetchone()
            if row and Path(row["audio_path"]).is_file():
                return row["audio_path"], row["transcript"]
    return None


def spoken_text(script: Script, line: Line, normalize: Normalize) -> str:
    """The text the engine reads; training data uses the same (lingo.train)."""
    return normalize(line.text, "hi" if script.numbers == "hi" else "en")


def build_form(request: RunRequest, line: Line, normalize: Normalize) -> tuple[dict, dict, dict]:
    """The ``/generate`` form, its file uploads and the metadata to record."""
    script = request.script
    spoken = spoken_text(script, line, normalize)
    english: list[dict] = []
    if request.engine in hinglish.ENGINES:
        # This engine reads only Indian scripts: English words in Devanagari.
        spoken, english = hinglish.convert(spoken)
    voice = line.voice or request.profile_id
    form = {
        "text": spoken,
        "language": ENGINE_LANGUAGE,
        "engine": request.engine,
        "seed": str(line.seed),
        "effect_preset": EFFECT_PRESET,
        "wav_bits": WAV_BITS,
    }
    from lingo.train import registry

    adapter = registry.active(request.engine, voice)
    if adapter:
        # The adapter was trained on text alone, with the emotion as a written
        # direction (lingo.train.dataset.training_text): no reference clip.
        form["adapter"] = adapter
    elif voice:
        form["profile_id"] = voice
    meta = {"emotion_method": None, "emotion_direction": "", "emotion_reference": None,
            "adapter": adapter}
    files: dict = {}
    try:
        delivery = emotion_map.for_engine(request.engine, line.emotion, line.intensity)
    except emotion_map.UnsupportedEngine:
        delivery = None
    if delivery is not None:
        meta["emotion_method"] = delivery.method
        clip = None
        one_voice = script.passage and delivery.method in ONE_VOICE_METHODS
        if adapter:
            pass
        elif one_voice:
            # A passage is heard as one take: every line is spoken from the same
            # clip, so the voice doesn't change at the joins; the emotion goes in
            # the direction (or exaggeration). Without a neutral clip, the profile.
            clip = _emotion_reference(voice, "neutral", neutral_fallback=False)
            meta["voice_anchor"] = clip[0] if clip else voice
        elif delivery.method == "emotion_reference":
            clip = _emotion_reference(voice, line.emotion)
        elif delivery.reference_first:
            clip = _emotion_reference(voice, line.emotion, neutral_fallback=False)
        if clip is not None:
            _use_clip(form, files, meta, clip)
        if delivery.method == "instruct" and adapter:
            # The words the adapter was trained on, frozen in its model card
            # (cards from before the table existed use the emotion map's).
            frozen = _adapter_direction(adapter, line)
            direction = (delivery.direction if frozen is None else frozen) or ""
            if direction:
                form["emotion"] = direction
            meta["emotion_direction"] = direction
        elif delivery.method == "instruct" and one_voice:
            # Always a direction: VoxCPM2 then uses the clip (or the profile's)
            # for timbre only, on every line alike, instead of continuing it.
            direction = delivery.direction or delivery.steady_direction
            if direction:
                form["emotion"] = direction
            meta["emotion_direction"] = direction
        elif delivery.method == "instruct":
            if clip is not None:
                # A written direction switches VoxCPM2 from continuing the clip
                # (which copies its delivery) to using it for timbre only.
                meta["emotion_method"] = "emotion_reference"
            elif delivery.direction:
                form["emotion"] = delivery.direction
                meta["emotion_direction"] = delivery.direction
        elif delivery.method == "exaggeration":
            # /generate's graded route: the line's emotion plus emo_alpha, which
            # the engine maps back to exaggeration (engines.chatterbox_hi).
            from engines.chatterbox_hi import cfg_weight_for, exaggeration_to_alpha

            exaggeration = delivery.params["exaggeration"]
            form["emotion"] = line.emotion
            form["emo_alpha"] = str(exaggeration_to_alpha(exaggeration))
            meta["exaggeration"] = exaggeration
            meta["cfg_weight"] = cfg_weight_for(exaggeration)
            meta["watermark"] = _chatterbox_watermark()
    meta["spoken_text"] = spoken
    if english:
        meta["english_words"] = english
        meta["unreviewed_words"] = sorted({e["word"] for e in english if not e["reviewed"]})
    return form, files, meta


def _adapter_direction(adapter: str, line: Line) -> str | None:
    from lingo.train import registry

    try:
        _, card = registry.card_of(adapter)
    except (registry.InvalidAdapter, OSError, ValueError):
        return None
    return ((card.get("directions") or {}).get(line.emotion) or {}).get(str(line.intensity))


def _use_clip(form: dict, files: dict, meta: dict, clip: tuple[str, str]) -> None:
    audio_path, transcript = clip
    files["ref_audio"] = audio_path
    if transcript:
        form["ref_text"] = transcript
    # /generate ignores an uploaded clip whenever a profile is named, so the
    # clip replaces the profile; the voice is still recorded in meta.json.
    form.pop("profile_id", None)
    meta["emotion_reference"] = audio_path


def _chatterbox_watermark() -> bool:
    try:
        from lingo.core import settings

        return bool(settings.get("chatterbox_watermark"))
    except Exception:  # noqa: BLE001 — mirrors the engine: unreadable means on
        return True


def _write_atomic(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, target)


async def _record(
    request: RunRequest, line: Line, audio: bytes, headers: dict, meta: dict, master: Master | None
) -> dict:
    folder = _folder(request, line)
    raw = folder / "raw.wav"
    _write_atomic(raw, audio)
    loudness = None
    if master is None:
        _write_atomic(folder / "audio.wav", audio)
    else:
        try:
            loudness = await asyncio.to_thread(master, raw, folder / "audio.wav")
        except Exception as exc:  # noqa: BLE001 — a take without mastering is no take
            raise LineFailed(f"mastering failed: {exc}") from exc
    used_seed = headers.get("x-seed") or str(line.seed)
    record = {
        "script_id": request.script.id,
        "line_id": line.id,
        "text": line.text,
        "numbers": request.script.numbers,
        "emotion": line.emotion,
        "intensity": line.intensity,
        "gesture_cue": line.gesture_cue,
        "pause_after_ms": line.pause_after_ms,
        "engine": request.engine,
        "voice": line.voice or request.profile_id,
        "seed": int(used_seed) if used_seed.isdigit() else line.seed,
        "duration_s": float(headers.get("x-audio-duration") or 0) or None,
        "app_audio_id": headers.get("x-audio-id"),
        "effect_preset": EFFECT_PRESET,
        "wav_bits": int(WAV_BITS),
        "loudness": loudness,
        "created_at": time.time(),
        **meta,
    }
    _write_atomic(folder / "meta.json", json.dumps(record, ensure_ascii=False, indent=2).encode("utf-8"))
    return record


async def _best_take(request: RunRequest, line: Line, form: dict, files: dict, meta: dict,
                     synthesize: Synthesize, score: Score) -> tuple[bytes, dict]:
    """Generate ``request.takes`` takes of ``line``, keep the best one."""
    from lingo.eval import gate

    folder = _folder(request, line) / "takes"
    for stale in folder.glob("take-*.wav"):  # from an earlier run of this line
        stale.unlink(missing_ok=True)
    takes: list[tuple[bytes, dict]] = []
    scored: list[dict] = []
    for number in range(1, request.takes + 1):
        seed = line.seed + (number - 1) * 7919  # distinct, reproducible seeds
        audio, headers = await synthesize({**form, "seed": str(seed)}, files or None)
        path = folder / f"take-{number}.wav"
        _write_atomic(path, audio)
        try:
            result = await asyncio.to_thread(score, path, meta["spoken_text"], line.emotion, meta.get("adapter"))
        except Exception as exc:  # noqa: BLE001 — an unscored take still counts, last
            result = {"cer": 1.0, "sane": False, "problems": [f"not scored: {type(exc).__name__}"]}
        takes.append((audio, {name.lower(): value for name, value in headers.items()}))
        scored.append({"take": number, "seed": seed, **{key: result.get(key) for key in (
            "cer", "sane", "problems", "sim", "prosody_match", "dnsmos", "transcript")}})
    best = gate.best_take(scored)
    meta["takes"] = scored
    meta["best_take"] = best + 1
    audio, headers = takes[best]
    headers.setdefault("x-seed", str(scored[best]["seed"]))
    return audio, headers


async def run(
    request: RunRequest, synthesize: Synthesize, normalize: Normalize, master: Master | None = None,
    score: Score | None = None,
) -> AsyncIterator[dict]:
    """Yield a ``progress`` event per line, then one ``done`` (or ``error``)."""
    lines = selected_lines(request)
    total = len(lines)
    results: list[dict] = []
    failures: list[dict] = []
    for index, line in enumerate(lines):
        yield {"type": "progress", "line_id": line.id, "index": index, "total": total,
               "pct": round(100 * index / total)}
        form, files, meta = build_form(request, line, normalize)
        started = time.perf_counter()
        try:
            if request.takes > 1 and score is not None:
                audio, lowered = await _best_take(request, line, form, files, meta, synthesize, score)
            else:
                audio, headers = await synthesize(form, files or None)
                lowered = {k.lower(): v for k, v in headers.items()}
            # Engine time for every take of the line (scoring excluded when
            # there is one take; best-of-N includes its scoring).
            meta["generation_s"] = round(time.perf_counter() - started, 3)
            results.append(await _record(request, line, audio, lowered, meta, master))
        except LineFailed as exc:
            failures.append({"line_id": line.id, "reason": str(exc)})
            yield {"type": "line_failed", "line_id": line.id, "reason": str(exc)}
    if results:
        yield {"type": "done", "script_id": request.script.id, "generated": len(results),
               "failed": failures, "lines": [r["line_id"] for r in results]}
    else:
        reason = failures[0]["reason"] if failures else "Nothing was generated."
        yield {"type": "error", "error_code": "lingo_script_failed",
               "reason": f"No line could be generated: {reason}"}


def outputs(script_id: str) -> list[dict]:
    """Recorded ``meta.json`` of every generated line of a script."""
    root = paths.outputs_dir() / script_id
    found = []
    if root.is_dir():
        for meta in sorted(root.glob("*/meta.json")):
            try:
                found.append(json.loads(meta.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
    return found
