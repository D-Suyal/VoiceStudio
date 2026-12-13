"""Frozen training manifests (plan Track 5.7, data-spec §7).

``build`` writes the next ``manifests/vNNN/`` from approved takes only:

    tts.jsonl           one line per sentence (derived/segments/<line>.wav)
    face.jsonl          one line per take with face.json
    gesture.jsonl       one line per take with body.bvh and gestures.json
    emotion_text.jsonl  one line per script sentence, for the emotion tagger
    splits.json         train / val / test, by take (never by sentence)
    manifest.json       what went in, every file's SHA-256 and the content hash

A version is never rewritten: its files are made read-only, and ``verify``
recomputes every hash, so a model card that names a version and its content
hash (``reference``) always points at exactly the data the model saw.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import stat
from pathlib import Path

from lingo.core import schemas
from lingo.validate import check as check_mod
from lingo.validate.crosscheck import audio_seconds, sha256
from lingo.validate.layout import SEGMENTS, DataRoot, Take

VERSION = re.compile(r"^v\d{3}$")
SPLITS = (("train", 0.8), ("val", 0.9), ("test", 1.0))
WITHDRAWN = "WITHDRAWN.json"


class ManifestError(ValueError):
    pass


def folder(root: Path) -> Path:
    return Path(root) / "manifests"


def versions(root: Path) -> list[str]:
    base = folder(root)
    return sorted(p.name for p in base.glob("v[0-9][0-9][0-9]") if p.is_dir()) if base.is_dir() else []


def next_version(root: Path) -> str:
    existing = versions(root)
    return f"v{int(existing[-1][1:]) + 1:03d}" if existing else "v001"


def _split(key: str) -> str:
    fraction = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) / 0x100000000
    return next(name for name, upper in SPLITS if fraction < upper)


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _rel(data: DataRoot, path: Path) -> str:
    return path.resolve().relative_to(data.root.resolve()).as_posix()


def _lines(data: DataRoot, takes: list[Take], split_of: dict[str, str], held_out: set[str]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {"tts": [], "face": [], "gesture": [], "emotion_text": []}
    texts: dict[tuple[str, str], dict] = {}
    for take in takes:
        doc, split = take.doc, split_of[take.id]
        emotions = {s["sentence"]: s for s in _read(take.path("emotion"))["segments"]}
        transcript = _read(take.path("transcript"))
        base = {"take": take.id, "speaker": doc["speaker"], "split": split}
        for sentence in transcript["sentences"]:
            wav = take.folder / SEGMENTS / f"{sentence['id']}.wav"
            label = emotions.get(sentence["id"])
            if label is None or not wav.is_file():
                continue
            out["tts"].append({**base, "audio": _rel(data, wav), "text": sentence["spoken"],
                               "emotion": label["emotion"], "intensity": label["intensity"],
                               "duration": round(audio_seconds(wav) or 0.0, 3)})
        paths = {"audio": _rel(data, take.path("audio")), "emotion": _rel(data, take.path("emotion"))}
        if take.has("face"):
            out["face"].append({**base, **paths, "face": _rel(data, take.path("face"))})
        if take.has("body") and take.has("gestures"):
            out["gesture"].append({**base, **paths, "body": _rel(data, take.path("body")),
                                   "transcript": _rel(data, take.path("transcript")),
                                   "gestures": _rel(data, take.path("gestures"))})
        script = data.scripts[doc["script"]]
        order = [line["id"] for line in script["lines"]]
        by_id = {line["id"]: line for line in script["lines"]}
        for line_id in doc["lines"]:
            label = emotions.get(line_id)
            if label is None or (doc["script"], line_id) in texts:
                continue
            previous = order[order.index(line_id) - 1] if order.index(line_id) > 0 else None
            # The text model's split follows the script, so a script never sits in two splits.
            texts[(doc["script"], line_id)] = {
                "text": by_id[line_id]["text"], "previous": by_id[previous]["text"] if previous else "",
                "emotion": label["emotion"], "intensity": label["intensity"], "script": doc["script"],
                "split": "test" if doc["script"] in held_out else _split(doc["script"])}
    out["emotion_text"] = list(texts.values())
    return out


def _freeze(path: Path) -> None:
    os.chmod(path, stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)


def build(root: Path | str, *, held_out_scripts: tuple[str, ...] = (), now: dt.datetime | None = None) -> dict:
    """Write the next manifest version from the approved takes; raises ManifestError."""
    data, _ = check_mod.validate(root)
    approved = [t for t in data.takes if t.doc is not None and t.doc["status"] == "approved"]
    if not approved:
        raise ManifestError("No approved takes: approve takes before building a manifest.")
    problems = [p for take in approved for p in check_mod.blocking(data, take)]
    if problems:
        raise ManifestError("Approved takes no longer pass their checks: "
                            + "; ".join(f"{p.where}: {p.message}" for p in problems[:8]))
    unknown = sorted(set(held_out_scripts) - set(data.scripts))
    if unknown:
        raise ManifestError(f"Unknown held-out scripts: {', '.join(unknown)}.")
    held_out = set(held_out_scripts)
    split_of = {t.id: "test" if t.doc["script"] in held_out else _split(t.id) for t in approved}
    lines = _lines(data, approved, split_of, held_out)
    for kind, rows in lines.items():
        for row in rows:
            found = schemas.validate("manifest-line", row)
            if found:
                raise ManifestError(f"{kind}.jsonl line for {row.get('take', row.get('text', ''))}: {found[0]}")
    version = next_version(data.root)
    target = folder(data.root) / version
    target.mkdir(parents=True)
    files = {}
    for kind, rows in lines.items():
        path = target / f"{kind}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        files[path.name] = sha256(path)
    splits = {"by": "take", "held_out_scripts": sorted(held_out), "takes": split_of}
    (target / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    files["splits.json"] = sha256(target / "splits.json")
    referenced = sorted({row[key] for rows in lines.values() for row in rows
                         for key in ("audio", "face", "body", "transcript", "gestures", "emotion")
                         if isinstance(row.get(key), str) and "/" in row[key]})
    content = {path: sha256(data.root / path) for path in referenced}
    content_hash = hashlib.sha256(json.dumps({"files": files, "data": content}, sort_keys=True).encode()).hexdigest()
    manifest = {
        "version": version,
        "created_at": (now or dt.datetime.now(dt.timezone.utc)).isoformat(timespec="seconds"),
        "takes": sorted(t.id for t in approved),
        "speakers": sorted({t.doc["speaker"] for t in approved}),
        "counts": {kind: len(rows) for kind, rows in lines.items()},
        "splits": {name: sum(1 for s in split_of.values() if s == name) for name, _ in SPLITS},
        "files": files, "data": content, "content_hash": content_hash,
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for path in target.iterdir():
        _freeze(path)
    return manifest


def load(root: Path | str, version: str) -> dict:
    if not VERSION.fullmatch(version):
        raise ManifestError(f"Invalid manifest version {version!r}.")
    path = folder(Path(root)) / version / "manifest.json"
    if not path.is_file():
        raise ManifestError(f"No manifest {version}.")
    return _read(path)


def verify(root: Path | str, version: str) -> dict:
    """Recompute every hash of ``version``; any change or a withdrawal makes it unusable."""
    root = Path(root)
    manifest = load(root, version)
    base = folder(root) / version
    changed = [name for name, digest in manifest["files"].items()
               if not (base / name).is_file() or sha256(base / name) != digest]
    data_changed = [path for path, digest in manifest["data"].items()
                    if not (root / path).is_file() or sha256(root / path) != digest]
    withdrawn = _read(base / WITHDRAWN) if (base / WITHDRAWN).is_file() else None
    usable = not changed and not data_changed and withdrawn is None
    return {"version": version, "content_hash": manifest["content_hash"], "usable": usable,
            "changed_files": changed, "changed_data": data_changed, "withdrawn": withdrawn}


def reference(root: Path | str, version: str) -> dict:
    """What a trained model's card records about its data (plan Track 5.7)."""
    result = verify(root, version)
    if not result["usable"]:
        raise ManifestError(f"Manifest {version} can't be used for training: it changed or a speaker withdrew.")
    return {"manifest_version": version, "content_hash": result["content_hash"]}
