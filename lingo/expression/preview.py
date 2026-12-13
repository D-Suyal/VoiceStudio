"""``preview.html`` next to a line's ``face.json``: a 2D face playing it with the audio.

Open it in a browser (the line's ``audio.wav`` sits next to it). The face is a
simple drawing driven by the same values a Unity character gets: lids from
blinks and squints, irises from the eye angles, brows, the mouth's opening,
width and rounding, and the head's turn and tilt. It shows timing and
character of the motion, not how the final avatar looks.
"""

from __future__ import annotations

import json
from pathlib import Path

TEMPLATE = Path(__file__).with_name("preview.html")
STRENGTH = {1: "slightly", 2: "normal", 3: "strongly"}


def page(face: dict, meta: dict) -> str:
    data = {"channels": face["channels"], "fps": face["fps"], "frames": face["frames"],
            "line": meta.get("line_id", ""), "text": meta.get("text") or meta.get("spoken_text", ""),
            "emotion": meta.get("emotion", ""), "strength": STRENGTH.get(meta.get("intensity"), "")}
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return TEMPLATE.read_text(encoding="utf-8").replace("/*FACE_DATA*/null", blob, 1)


def write(folder: Path, face: dict, meta: dict) -> Path:
    target = Path(folder) / "preview.html"
    target.write_text(page(face, meta), encoding="utf-8")
    return target
