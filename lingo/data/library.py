"""Gesture library (plan Track 4.9): cut library gestures out of approved takes.

Every gesture segment marked ``"library": true`` in an approved take's
``gestures.json`` becomes a clip: its frames of ``body.bvh`` (same skeleton,
30 fps) as ``library/gestures/g_NNNNNN.bvh``, and an entry in ``index.json``
with its type, hand, details, length, emotion (the label of the sentence it
falls in), speaker and source. Clips already cut are not cut again.
"""

from __future__ import annotations

import json
from pathlib import Path

BODY_FPS = 30


def _split_bvh(text: str) -> tuple[list[str], list[str]]:
    lines = text.splitlines()
    motion = lines.index("MOTION")
    rows = [line for line in lines[motion + 1:] if line.strip() and not line.startswith(("Frames:", "Frame Time:"))]
    return lines[:motion], rows


def _emotion_at(take: Path, moment: float) -> str | None:
    path = take / "derived" / "emotion.json"
    if not path.is_file():
        return None
    for segment in json.loads(path.read_text(encoding="utf-8"))["segments"]:
        if segment["start"] <= moment <= segment["end"]:
            return segment["emotion"]
    return None


def cut(root: Path) -> dict:
    root = Path(root)
    folder = root / "library" / "gestures"
    index_path = folder / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.is_file() else {"version": 1, "clips": []}
    known = {(c["source"].get("take"), c["source"].get("start"), c["source"].get("end")) for c in index["clips"]}
    number = max((int(c["id"][2:]) for c in index["clips"]), default=0)
    added = []
    for take_json in sorted(root.glob("sessions/*/takes/*/take.json")):
        take = take_json.parent
        doc = json.loads(take_json.read_text(encoding="utf-8"))
        gestures, body = take / "derived" / "gestures.json", take / "derived" / "body.bvh"
        if doc.get("status") != "approved" or not gestures.is_file() or not body.is_file():
            continue
        header, rows = _split_bvh(body.read_text(encoding="utf-8"))
        for segment in json.loads(gestures.read_text(encoding="utf-8"))["segments"]:
            source = (doc["id"], segment["start"], segment["end"])
            if not segment.get("library") or source in known:
                continue
            first, last = round(segment["start"] * BODY_FPS), round(segment["end"] * BODY_FPS)
            frames = rows[first:last]
            if not frames:
                continue
            number += 1
            clip_id = f"g_{number:06d}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{clip_id}.bvh").write_text(
                "\n".join([*header, "MOTION", f"Frames: {len(frames)}", f"Frame Time: {1 / BODY_FPS:.7f}", *frames])
                + "\n", encoding="utf-8")
            entry = {"id": clip_id, "file": f"{clip_id}.bvh", "type": segment["type"], "hand": segment["hand"],
                     "duration_s": round(len(frames) / BODY_FPS, 3), "speaker": doc["speaker"],
                     "source": {"take": doc["id"], "start": segment["start"], "end": segment["end"]}}
            for field in ("count", "target", "sign"):
                if field in segment:
                    entry[field] = segment[field]
            emotion = _emotion_at(take, (segment["start"] + segment["end"]) / 2)
            if emotion:
                entry["emotion"] = emotion
            index["clips"].append(entry)
            known.add(source)
            added.append(clip_id)
    if added:
        folder.mkdir(parents=True, exist_ok=True)
        index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"added": added, "clips": len(index["clips"])}
