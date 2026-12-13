"""Processing (plan Track 4.2, 4.3, 4.5): recorded takes -> processed takes.

For each take with status ``recorded`` (or the takes named), in order:

1. sync every device to the microphone (``take.json`` -> ``sync``);
2. write the master ``derived/audio.wav``;
3. import the face CSV into ``derived/face.json`` at the synced offset;
4. cut ``derived/segments/`` when the take already has a transcript;

then set the status to ``processed``. A take that fails keeps its status and
reports why; the others go on. Everything here is rebuilt from ``raw/``, so a
take can be processed again at any time (``--again``).
"""

from __future__ import annotations

import json
from pathlib import Path

from lingo.core import schemas
from lingo.data import face, master, media, sync

DERIVED_AUDIO = "derived/audio.wav"


def process_take(take_folder: Path) -> dict:
    path = take_folder / "take.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    raw = doc["raw"]
    steps = []
    if raw.get("cameras") or raw.get("face_video") or raw.get("face_csv"):
        doc["sync"] = sync.sync_take(take_folder, raw)
        steps.append("sync")
    duration = master.write_audio(take_folder / raw["audio"], take_folder / DERIVED_AUDIO)
    doc["duration_s"] = round(duration, 3)
    steps.append("audio")
    if raw.get("face_csv"):
        built = face.build(take_folder / raw["face_csv"], doc["sync"]["offsets_s"]["face_csv"], duration,
                           raw["face_csv"])
        (take_folder / "derived" / "face.json").write_text(json.dumps(built), encoding="utf-8")
        steps.append("face")
    transcript = take_folder / "derived" / "transcript.json"
    if transcript.is_file():
        master.write_segments(take_folder / DERIVED_AUDIO, transcript, take_folder / "derived" / "segments")
        steps.append("segments")
    if doc["status"] == "recorded":
        doc["status"] = "processed"
    found = schemas.validate("take", doc)
    if found:
        raise ValueError(f"take.json would be invalid: {found[0]}")
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"take": doc["id"], "status": doc["status"], "steps": steps,
            "sync": doc.get("sync", {}).get("offsets_s"), "max_error_ms": doc.get("sync", {}).get("max_error_ms")}


def process(root: Path, takes: tuple[str, ...] = (), again: bool = False) -> dict:
    done, failed = [], []
    for path in sorted(Path(root).glob("sessions/*/takes/*/take.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            failed.append({"take": path.parent.name, "reason": f"take.json can't be read: {exc}"})
            continue
        if takes and doc.get("id") not in takes:
            continue
        if not takes and not (doc.get("status") == "recorded" or again):
            continue
        try:
            done.append(process_take(path.parent))
        except (sync.SyncError, media.MediaError, face.FaceImportError, OSError, ValueError, KeyError) as exc:
            failed.append({"take": doc.get("id", path.parent.name), "reason": str(exc)})
    return {"processed": done, "failed": failed}
