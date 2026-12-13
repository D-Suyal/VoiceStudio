"""The data folder (docs/lingo/data-spec.md §4), and loading its files once.

    <root>/taxonomies/*.json
    <root>/scripts/scr_NNNN.json
    <root>/speakers/spk_NNN/speaker.json (+ consent/)
    <root>/sessions/ses_YYYYMMDD_spkNNN/session.json
    <root>/sessions/<session>/takes/tk_NNNN/take.json, raw/, derived/, review.json
    <root>/library/gestures/index.json
    <root>/manifests/vNNN/

Taxonomies are read from the data folder's own ``taxonomies/`` first (data-spec
§5: they are copied into each dataset) and from the packaged ones otherwise.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from lingo.core import schemas, taxonomy
from lingo.validate.report import Report

#: Derived files a take may have (data-spec §6), by role.
DERIVED = {
    "audio": "derived/audio.wav",
    "transcript": "derived/transcript.json",
    "emotion": "derived/emotion.json",
    "emotion_relabel": "derived/emotion.relabel.json",
    "face": "derived/face.json",
    "body_points": "derived/body_points.npz",
    "body": "derived/body.bvh",
    "gestures": "derived/gestures.json",
    "qc": "derived/qc.json",
}
SEGMENTS = "derived/segments"


@dataclass
class Take:
    folder: Path
    session_folder: Path
    doc: dict | None = None            # take.json, None when missing or invalid
    review: dict | None = None

    @property
    def id(self) -> str:
        return (self.doc or {}).get("id") or self.folder.name

    def path(self, role: str) -> Path:
        return self.folder / DERIVED[role]

    def has(self, role: str) -> bool:
        return self.path(role).is_file()


@dataclass
class DataRoot:
    root: Path
    report: Report
    scripts: dict[str, dict] = field(default_factory=dict)
    speakers: dict[str, dict] = field(default_factory=dict)
    speaker_folders: dict[str, Path] = field(default_factory=dict)
    sessions: dict[str, dict] = field(default_factory=dict)
    session_folders: dict[str, Path] = field(default_factory=dict)
    takes: list[Take] = field(default_factory=list)
    _json: dict[Path, object] = field(default_factory=dict)

    # ── loading ──────────────────────────────────────────────────────────
    def load_json(self, path: Path, schema: str | None = None) -> dict | None:
        """``path`` parsed and schema-checked once; problems go to the report."""
        path = Path(path)
        if path in self._json:
            return self._json[path]
        doc = None
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            self.report.error("file.missing", path, "The file is missing.")
        except (OSError, UnicodeDecodeError) as exc:
            self.report.error("file.unreadable", path, f"The file can't be read: {exc}.")
        except ValueError as exc:
            self.report.error("file.not_json", path, f"Not valid JSON: {exc}.")
        if doc is not None and schema:
            found = schemas.validate(schema, doc)
            for problem in found:
                self.report.error("file.schema", path, f"{problem.path or '(root)'}: {problem.message}")
            if found:
                doc = None  # cross-checks only run on files of the right shape
        self._json[path] = doc
        return doc

    def taxonomy(self, name: str) -> dict | None:
        """A versioned taxonomy, e.g. ``emotions.v1``: the data folder's copy, then the packaged one."""
        own = self.root / "taxonomies" / f"{name}.json"
        if own.is_file():
            return self.load_json(own)
        try:
            return taxonomy.load(name)
        except taxonomy.UnknownTaxonomy:
            return None

    # ── discovery ────────────────────────────────────────────────────────
    def discover(self) -> DataRoot:
        if not self.root.is_dir():
            self.report.error("root.missing", self.root, "The data folder doesn't exist.")
            return self
        for path in sorted((self.root / "scripts").glob("*.json")):
            doc = self.load_json(path, "script")
            if doc is not None:
                self._unique("script", doc["id"], path, self.scripts, doc)
                if doc["id"] != path.stem:
                    self.report.error("script.name", path, f"The file is named {path.name} but holds {doc['id']}.")
        for folder in sorted(p for p in (self.root / "speakers").glob("*") if p.is_dir()):
            doc = self.load_json(folder / "speaker.json", "speaker")
            if doc is not None:
                if doc["id"] != folder.name:
                    self.report.error("speaker.name", folder / "speaker.json",
                                      f"The folder is {folder.name} but the speaker is {doc['id']}.")
                self._unique("speaker", doc["id"], folder, self.speakers, doc)
                self.speaker_folders[doc["id"]] = folder
        for folder in sorted(p for p in (self.root / "sessions").glob("*") if p.is_dir()):
            doc = self.load_json(folder / "session.json", "session")
            if doc is not None:
                if doc["id"] != folder.name:
                    self.report.error("session.name", folder / "session.json",
                                      f"The folder is {folder.name} but the session is {doc['id']}.")
                self._unique("session", doc["id"], folder, self.sessions, doc)
                self.session_folders[doc["id"]] = folder
            for take_folder in sorted(p for p in (folder / "takes").glob("*") if p.is_dir()):
                take = Take(take_folder, folder, self.load_json(take_folder / "take.json", "take"))
                if (take_folder / "review.json").is_file():
                    take.review = self.load_json(take_folder / "review.json", "review")
                if take.doc is not None and take.doc["id"] != take_folder.name:
                    self.report.error("take.name", take_folder / "take.json",
                                      f"The folder is {take_folder.name} but the take is {take.doc['id']}.")
                self.takes.append(take)
        seen: dict[str, Path] = {}
        for take in self.takes:
            if take.doc is None:
                continue
            if take.id in seen:
                self.report.error("take.duplicate_id", take.folder / "take.json",
                                  f"Take id {take.id} is also used in {self.report.where(seen[take.id])}; IDs are never reused.")
            seen.setdefault(take.id, take.folder)
        return self

    def _unique(self, kind: str, ident: str, path: Path, into: dict, doc: dict) -> None:
        if ident in into:
            self.report.error(f"{kind}.duplicate_id", path, f"The {kind} id {ident} is used twice; IDs are never reused.")
        into.setdefault(ident, doc)


def open_root(root: Path | str, report: Report | None = None) -> DataRoot:
    root = Path(root)
    return DataRoot(root, report or Report(root)).discover()
