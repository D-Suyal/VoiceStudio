"""Joining a script's mastered lines into one passage, with its planned pauses.

A directed script (``lingo.tts.director``) gives each line ``pause_after_ms``.
After the lines are generated, they are joined in script order:

    <DATA_DIR>/lingo/outputs/<script_id>/passage.wav    every line, with pauses
    <DATA_DIR>/lingo/outputs/<script_id>/timing.json    where each line starts and ends

Pauses are filled with the takes' own room tone, not digital silence, so the
passage never drops to dead air between lines (``services.audio_dsp.fill_gaps``).
Each line is already mastered to the same loudness, so joining keeps it, and
its tone (bass and brightness) is matched to the passage's typical tone
(``lingo.tts.tone``), so the voice doesn't change at the joins.
Regenerating one line and joining again updates the passage (FR-5).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from lingo.core import paths
from lingo.tts import tone
from lingo.tts.script import Script

#: Pause after a line that doesn't set one.
DEFAULT_PAUSE_MS = 350
PASSAGE = "passage.wav"
TIMING = "timing.json"


class AssemblyFailed(RuntimeError):
    pass


def assemble(script: Script, *, fill: str = "room_tone", match_tone: bool = True) -> dict:
    """Write ``passage.wav`` and ``timing.json``; every line must be generated."""
    import numpy as np
    import soundfile as sf

    root = paths.outputs_dir() / script.id
    missing = [line.id for line in script.lines if not (root / line.id / "audio.wav").is_file()]
    if missing:
        raise AssemblyFailed(f"Generate these lines first: {', '.join(missing)}.")
    rate = None
    voices = []
    for line in script.lines:
        try:
            audio, sr = sf.read(root / line.id / "audio.wav", dtype="float32", always_2d=True)
        except (RuntimeError, OSError) as exc:  # soundfile's errors are RuntimeErrors
            raise AssemblyFailed(f"{line.id}'s audio can't be read: {exc}") from exc
        if rate is None:
            rate = sr
        elif sr != rate:
            raise AssemblyFailed(f"{line.id} is {sr} Hz, the other lines are {rate} Hz.")
        voices.append(np.ascontiguousarray(audio.mean(axis=1)))
    pauses = [DEFAULT_PAUSE_MS if line.pause_after_ms is None else line.pause_after_ms
              for line in script.lines]
    joined, spans, tone_db = join(voices, rate, pauses, fill=fill, match_tone=match_tone)
    timing = [{"line_id": line.id, "start_s": start, "end_s": end, "emotion": line.emotion,
               "intensity": line.intensity, "text": line.text, "tone_match_db": db}
              for line, (start, end), db in zip(script.lines, spans, tone_db)]
    target = root / PASSAGE
    tmp = target.with_suffix(".part.wav")
    sf.write(tmp, joined, rate, subtype="PCM_24")
    os.replace(tmp, target)
    report = {"script_id": script.id, "duration_s": round(len(joined) / rate, 3), "sample_rate": rate,
              "lines": timing, "fill": fill, "tone_matched": match_tone}
    (root / TIMING).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return {**report, "path": str(target)}


def join(voices: list, rate: int, pauses_ms: list[int], *, fill: str = "room_tone",
         match_tone: bool = True) -> tuple:
    """Mono lines joined with the pause after each (the last line's is ignored).

    Returns ``(audio, [(start_s, end_s) per line], [tone correction dB per line])``.
    Shared by ``assemble`` and the app's directed takes (``lingo.tts.speak``).
    """
    import numpy as np
    import torch

    from services.audio_dsp import fill_gaps

    if match_tone:
        voices, tone_db = tone.match(voices, rate)
    else:
        tone_db = [0.0] * len(voices)
    items: list = []
    spans = []
    cursor = 0
    for index, voice in enumerate(voices):
        mono = torch.from_numpy(np.ascontiguousarray(voice, dtype=np.float32))
        items.append(("a", mono))
        spans.append((round(cursor / rate, 3), round((cursor + mono.shape[-1]) / rate, 3)))
        cursor += mono.shape[-1]
        if index + 1 < len(voices):
            gap = round(rate * pauses_ms[index] / 1000)
            if gap:
                items.append(("s", gap))
                cursor += gap
    joined = torch.cat(fill_gaps(items, rate, mode=fill)).numpy()
    peak = float(np.abs(joined).max()) if joined.size else 0.0
    if peak > 1.0:  # room tone fades over line edges may add a hair; never clip
        joined = joined / peak
    return joined, spans, tone_db


def passage_path(script_id: str) -> Path:
    return paths.outputs_dir() / script_id / PASSAGE
