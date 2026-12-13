"""Animate a spoken line: ``face.json`` (data-spec §6.8) and ``emotion.json`` (§6.7).

For a line's audio and the text it says, with its emotion and strength:

1. word and letter timings from the aligner (``lingo.data.align``);
2. loudness, pitch and stressed words (``features``);
3. the mouth from the letters (``lingo.face.lipsync``);
4. the emotion's base face, blinks, gaze, head and brows (``rules``);

summed into the 52 ARKit blendshapes (clamped to 0..1) and the head and eye
angles, 60 frames a second for exactly the length of the audio. The same line
and seed always give the same animation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from lingo.core import taxonomy
from lingo.data import align as align_mod
from lingo.data import media
from lingo.expression import features as features_mod
from lingo.expression import rules
from lingo.face import lipsync

FPS = 60
SOURCE = "lingo.expression/1 (rules) + lingo.face.lipsync/1"
MAX_ANGLE_DEG = 30.0


def build(audio: np.ndarray, spoken: str, emotion: str, intensity: int, aligner, *, line_id: str = "l01",
          seed: int = 0, custom: dict | None = None) -> tuple[dict, dict, features_mod.Features]:
    """The face and emotion documents for one line (``audio``: 16 kHz mono)."""
    if emotion not in taxonomy.emotion_ids():
        raise ValueError(f"Unknown emotion {emotion!r}.")
    words, chars = aligner.align_detailed(audio, align_mod.words_of(spoken), custom=custom)
    feats = features_mod.extract(audio, words, chars, spoken)
    frames = int(round(feats.duration * FPS))
    rng = np.random.default_rng(seed)
    shapes = taxonomy.load("arkit52.v1")["blendshapes"]
    angles = taxonomy.load("arkit52.v1")["angles"]
    values = {name: np.zeros(frames) for name in shapes + angles}

    def add(channels: dict[str, np.ndarray]) -> None:
        for name, curve in channels.items():
            values[name] = values[name] + curve[:frames]

    add(rules.emotion_face(emotion, intensity, frames))
    add(lipsync.mouth(chars, feats.duration, feats.loudness, features_mod.FPS))
    add(rules.brows(frames, words, feats.stressed, feats.question, intensity))
    blink = rules.blinks(frames, emotion, rng, words[-1].end if words else None)
    values["eyeBlinkLeft"] = np.maximum(values["eyeBlinkLeft"], blink)
    values["eyeBlinkRight"] = np.maximum(values["eyeBlinkRight"], blink)
    yaw, pitch = rules.gaze(frames, emotion, rng, words, feats.question)
    values["leftEyeYaw"], values["rightEyeYaw"] = yaw, yaw.copy()
    values["leftEyePitch"], values["rightEyePitch"] = pitch, pitch.copy()
    add(rules.eye_blendshapes(yaw, pitch))
    motion = rules.head(frames, emotion, intensity, rng, words, feats.stressed, feats.question)
    values["headYaw"], values["headPitch"], values["headRoll"] = motion["yaw"], motion["pitch"], motion["roll"]

    matrix = np.stack([values[name] for name in shapes + angles], axis=1)
    matrix[:, : len(shapes)] = np.clip(matrix[:, : len(shapes)], 0.0, 1.0)
    matrix[:, len(shapes):] = np.clip(matrix[:, len(shapes):], -MAX_ANGLE_DEG, MAX_ANGLE_DEG)
    face = {"format": "lingo.face/1", "fps": FPS, "start": 0.0, "frame_count": frames,
            "channels": shapes + angles, "units": {"blendshapes": "0..1", "angles": "degrees"},
            "source": SOURCE, "frames": np.round(matrix, 4).tolist()}
    segment = {"sentence": line_id, "start": round(words[0].start, 3) if words else 0.0,
               "end": round(words[-1].end, 3) if words else round(feats.duration, 3),
               "emotion": emotion, "intensity": intensity, "source": "directed"}
    emotion_doc = {"format": "lingo.emotion/1", "taxonomy": "emotions.v1", "segments": [segment]}
    return face, emotion_doc, feats


def _seed(meta: dict, line_id: str) -> int:
    seed = meta.get("seed")
    return int(seed) if isinstance(seed, int) else sum(ord(c) for c in line_id)


def animate_line(folder: Path, aligner, *, custom: dict | None = None, preview: bool = False) -> dict:
    """Write ``face.json`` and ``emotion.json`` next to a generated line's ``audio.wav`` and ``meta.json``."""
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    line_id = meta.get("line_id") or folder.name
    audio = media.audio(folder / "audio.wav", align_mod.RATE)
    face, emotion_doc, feats = build(audio, meta["spoken_text"], meta["emotion"], int(meta.get("intensity") or 2),
                                     aligner, line_id=line_id, seed=_seed(meta, line_id), custom=custom)
    (folder / "face.json").write_text(json.dumps(face), encoding="utf-8")
    (folder / "emotion.json").write_text(json.dumps(emotion_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    if preview:
        from lingo.expression import preview as preview_mod

        preview_mod.write(folder, face, meta)
    return {"line": line_id, "frames": face["frame_count"], "words": len(feats.words),
            "stressed": [feats.words[i].word for i in feats.stressed], "question": feats.question}


def line_folders(path: Path) -> list[Path]:
    """A line folder, or every line folder under ``path`` (a script's or an engine's outputs)."""
    path = Path(path)
    if (path / "meta.json").is_file() and (path / "audio.wav").is_file():
        return [path]
    return sorted(p.parent for p in path.glob("*/meta.json") if (p.parent / "audio.wav").is_file())
