"""Consent withdrawal (plan Track 5.5, data-spec §10).

When a speaker withdraws, their recordings leave the data folder: their
``sessions/`` folders and gesture-library clips are deleted, every manifest
that contains them is marked unusable (``WITHDRAWN.json``), and models trained
on those manifests are listed for retraining.

``plan`` only reports what would happen. ``withdraw`` needs ``confirm=True``
and deletes. The speaker's ``speaker.json`` stays, marked ``withdrawn``, with
the signed release next to it: keeping proof of what was agreed and when it
ended is a legal decision, not this tool's. ``withdrawals.json`` at the data
root records the speaker id, the date and what was removed, with no personal
details.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import stat
from pathlib import Path

from lingo.core import paths
from lingo.validate import manifests
from lingo.validate.layout import open_root

RECORD = "withdrawals.json"


class WithdrawalError(ValueError):
    pass


def _size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _models_using(versions: set[str]) -> list[dict]:
    """Model cards (any trainer) that name one of ``versions`` as their manifest."""
    found = []
    base = paths.models_dir()
    if not versions or not base.is_dir():
        return found
    for card_path in base.rglob("model_card.json"):
        try:
            card = json.loads(card_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        used = (card.get("data") or {}).get("manifest_version") or card.get("manifest_version")
        if used in versions:
            found.append({"card": str(card_path), "manifest_version": used})
    return found


def plan(root: Path | str, speaker_id: str) -> dict:
    data = open_root(root)
    if speaker_id not in data.speakers:
        raise WithdrawalError(f"No speaker {speaker_id} in {data.root}.")
    sessions = [folder for sid, folder in data.session_folders.items()
                if data.sessions[sid]["speaker"] == speaker_id]
    takes = sorted(t.id for t in data.takes if t.doc is not None and t.doc["speaker"] == speaker_id)
    affected = []
    for version in manifests.versions(data.root):
        try:
            if speaker_id in manifests.load(data.root, version).get("speakers", []):
                affected.append(version)
        except (manifests.ManifestError, OSError, ValueError):
            continue
    library = data.root / "library" / "gestures" / "index.json"
    clips = []
    if library.is_file():
        index = json.loads(library.read_text(encoding="utf-8"))
        clips = [c["id"] for c in index.get("clips", []) if c.get("speaker") == speaker_id]
    return {
        "speaker": speaker_id,
        "sessions": [data.report.where(s) for s in sessions],
        "takes": takes,
        "bytes": sum(_size(s) for s in sessions),
        "library_clips": clips,
        "manifests": affected,
        "models_to_retrain": _models_using(set(affected)),
    }


def _remove_tree(path: Path) -> None:
    def make_writable(func, target, _exc):
        os.chmod(target, stat.S_IWRITE)
        func(target)

    shutil.rmtree(path, onerror=make_writable)  # noqa: PTH (onexc needs Python 3.12)


def withdraw(root: Path | str, speaker_id: str, *, confirm: bool = False, today: dt.date | None = None) -> dict:
    """Delete ``speaker_id``'s recordings (with ``confirm``); always returns the plan."""
    result = plan(root, speaker_id)
    if not confirm:
        return {**result, "done": False}
    root = Path(root)
    date = (today or dt.date.today()).isoformat()
    for session in result["sessions"]:
        _remove_tree(root / session)
    library = root / "library" / "gestures"
    if result["library_clips"]:
        index = json.loads((library / "index.json").read_text(encoding="utf-8"))
        for clip in index["clips"]:
            if clip["id"] in result["library_clips"]:
                (library / clip["file"]).unlink(missing_ok=True)
        index["clips"] = [c for c in index["clips"] if c["id"] not in result["library_clips"]]
        (library / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    for version in result["manifests"]:
        marker = manifests.folder(root) / version / manifests.WITHDRAWN
        marker.write_text(json.dumps({"speaker": speaker_id, "date": date,
                                      "reason": "consent withdrawn: rebuild the manifest and retrain"}, indent=2),
                          encoding="utf-8")
    speaker_file = root / "speakers" / speaker_id / "speaker.json"
    speaker = json.loads(speaker_file.read_text(encoding="utf-8"))
    speaker["consent"]["withdrawn"] = date
    speaker_file.write_text(json.dumps(speaker, ensure_ascii=False, indent=2), encoding="utf-8")
    record_path = root / RECORD
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else []
    record.append({"speaker": speaker_id, "date": date, "takes_removed": len(result["takes"]),
                   "bytes_removed": result["bytes"], "library_clips_removed": len(result["library_clips"]),
                   "manifests_marked": result["manifests"],
                   "models_to_retrain": [m["card"] for m in result["models_to_retrain"]]})
    record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return {**result, "done": True, "date": date}
