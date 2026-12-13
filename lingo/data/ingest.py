"""Import (plan Track 4.1): a recording day's files into the data folder.

The operator copies each device's card into its own folder of a "dump":

    <dump>/mic/                 microphone recordings (.wav)
    <dump>/iphone/              Live Link Face: <name>.csv and <name>.mov per take
    <dump>/cam_a/ cam_b/ cam_c/ camera recordings (.mp4 / .mov)
    <dump>/calibration/         ChArUco board videos, cam_a.mp4 ...

``sheet`` pairs the devices' files take by take into ``session-sheet.csv`` and
writes a ``session.json`` template. Every device heard the same clap and speech
as the microphone, so a device file goes with the microphone take whose sound
it matches (the sync's own comparison); file times are only the fallback for a
file without usable sound. The face CSV goes with the iPhone video of the same
name. A file that matches no take is left out with a warning. The operator fills
in each take's script and lines, and the session's speaker, date and devices.
``import_dump`` then copies every file into
``sessions/<session>/takes/<take>/raw/`` under its standard name, checks the
copy against the original's SHA-256, and writes ``take.json`` (status
``recorded``). The originals are never changed. A take whose microphone file
was imported before is skipped, so importing the same dump twice is safe.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
from pathlib import Path

from lingo.core import schemas
from lingo.validate.crosscheck import sha256

SHEET = "session-sheet.csv"
SESSION = "session.json"
COLUMNS = ["take", "script", "lines", "attempt", "mic", "face_csv", "face_video", "cam_a", "cam_b", "cam_c", "notes"]
CAMERAS = ("cam_a", "cam_b", "cam_c")
AUDIO_EXT, VIDEO_EXT = {".wav"}, {".mp4", ".mov"}
PIPELINE_VERSION = "0.1.0"
_LINE_RANGE = re.compile(r"^l(\d+)-l(\d+)$")


class DumpError(ValueError):
    """A dump that can't be imported, with every reason."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("; ".join(problems))


def _files(folder: Path, extensions: set[str]) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in extensions)


def _start(path: Path) -> float:
    """When a recording started, by its file clock: modified time minus its length."""
    from lingo.data import media

    length = 0.0
    try:
        length = media.info(path)["duration_s"] or 0.0
    except Exception:  # noqa: BLE001 — ordering falls back to the modified time
        pass
    return path.stat().st_mtime - length


def sheet(dump: Path, *, force: bool = False) -> dict:
    """Write ``session-sheet.csv`` (and a ``session.json`` template if missing)."""
    dump = Path(dump)
    target = dump / SHEET
    if target.exists() and not force:
        raise DumpError([f"{SHEET} already exists; use --force to make it again."])
    devices = {"mic": _files(dump / "mic", AUDIO_EXT)}
    iphone = dump / "iphone"
    devices["face_csv"] = _files(iphone, {".csv"})
    devices["face_video"] = _files(iphone, VIDEO_EXT)
    for camera in CAMERAS:
        devices[camera] = _files(dump / camera, VIDEO_EXT)
    if not devices["mic"]:
        raise DumpError(["No microphone recordings in mic/: every take needs one."])
    mics = sorted(devices["mic"], key=_start)
    warnings = []
    assigned = {"face_video": _pair_by_sound(mics, devices["face_video"], "iphone", warnings)}
    for camera in CAMERAS:
        assigned[camera] = _pair_by_sound(mics, devices[camera], camera, warnings)
    # Live Link Face names a take's CSV and video alike: the CSV follows its video.
    csvs = {p.stem: p for p in devices["face_csv"]}
    assigned["face_csv"] = {i: csvs.get(video.stem) for i, video in assigned["face_video"].items()}
    for orphan in sorted(set(csvs) - {v.stem for v in assigned["face_video"].values()}):
        warnings.append(f"iphone/{orphan}.csv has no matched video of the same name; it is left out.")
    rows = []
    for index, mic in enumerate(mics):
        row = {"take": str(index + 1), "script": "", "lines": "", "attempt": "1",
               "mic": mic.relative_to(dump).as_posix(), "notes": ""}
        for name in ("face_csv", "face_video", *CAMERAS):
            found = assigned[name].get(index)
            row[name] = found.relative_to(dump).as_posix() if found else ""
        rows.append(row)
    with target.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    if not (dump / SESSION).exists():
        (dump / SESSION).write_text(json.dumps(_session_template(dump, devices), indent=2), encoding="utf-8")
    return {"sheet": str(target), "takes": len(rows), "warnings": warnings}


def _pair_by_sound(mics: list[Path], files: list[Path], device: str, warnings: list[str]) -> dict[int, Path]:
    """Microphone take index -> the device file whose sound matches it best."""
    from lingo.data import media, sync

    if not files:
        return {}
    references = {}
    for index, mic in enumerate(mics):
        try:
            references[index] = media.audio(mic)
        except media.MediaError:
            continue
    scores = []
    for file in files:
        try:
            sound = media.audio(file)
        except media.MediaError:
            warnings.append(f"{device}/{file.name} has no readable sound; it is left out.")
            continue
        for index, reference in references.items():
            try:
                scores.append((sync.align(reference, sound).match, index, file))
            except sync.SyncError:
                continue
    pairs: dict[int, Path] = {}
    used: set[Path] = set()
    for score, index, file in sorted(scores, key=lambda s: -s[0]):
        if score >= sync.MIN_MATCH and index not in pairs and file not in used:
            pairs[index] = file
            used.add(file)
    for file in files:
        if file not in used:
            warnings.append(f"{device}/{file.name} matches no microphone take; it is left out.")
    return pairs


def _session_template(dump: Path, ordered: dict) -> dict:
    import soundfile as sf

    try:
        mic = sf.info(str(ordered["mic"][0]))
        rate, bits = mic.samplerate, {"PCM_16": 16, "PCM_24": 24, "PCM_32": 32, "FLOAT": 32}.get(mic.subtype, 24)
    except Exception:  # noqa: BLE001 — the operator fills it in
        rate, bits = 48000, 24
    calibration = [p.relative_to(dump).as_posix() for p in _files(dump / "calibration", VIDEO_EXT)]
    return {
        "id": "ses_YYYYMMDD_spkNNN", "speaker": "spk_NNN", "date": "YYYY-MM-DD", "room": "",
        "devices": {"mic": {"model": "", "sample_rate": rate, "bit_depth": bits},
                    "iphone": {"model": "", "app": "Live Link Face", "mode": "ARKit", "fps": 60},
                    "cameras": [{"id": c, "position": "", "fps": 60, "resolution": ""}
                                for c in CAMERAS if ordered.get(c)]},
        "calibration": {"board": "ChArUco 7x5", "files": calibration},
        "notes": "",
    }


def parse_lines(text: str) -> list[str]:
    """'l01 l02 l05' or 'l01-l05' (or a mix, comma or space separated) as line ids."""
    found = []
    for part in re.split(r"[,\s]+", text.strip()):
        if not part:
            continue
        match = _LINE_RANGE.match(part)
        if match:
            width = len(match.group(1))
            found += [f"l{n:0{width}d}" for n in range(int(match.group(1)), int(match.group(2)) + 1)]
        elif re.fullmatch(r"l\d{2,}", part):
            found.append(part)
        else:
            raise ValueError(f"{part!r} is not a line id")
    return found


def _existing_takes(root: Path) -> tuple[int, dict[str, str]]:
    """The highest take number in the data folder, and imported file hash -> take id."""
    highest, hashes = 0, {}
    for path in root.glob("sessions/*/takes/*/take.json"):
        number = path.parent.name.removeprefix("tk_")
        if number.isdigit():
            highest = max(highest, int(number))
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for digest in (doc.get("checksums") or {}).values():
            hashes[digest] = doc.get("id", path.parent.name)
    return highest, hashes


def _copy(source: Path, target: Path) -> str:
    """Copy and confirm the copy is identical; returns its SHA-256."""
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    original, copied = sha256(source), sha256(target)
    if original != copied:
        target.unlink(missing_ok=True)
        raise OSError(f"{source.name} changed while being copied; copy it again.")
    return copied


def _read_sheet(dump: Path) -> list[dict]:
    path = dump / SHEET
    if not path.is_file():
        raise DumpError([f"No {SHEET}: run the sheet command first, then fill in scripts and lines."])
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def import_dump(dump: Path, root: Path) -> dict:
    """Copy every take of the dump into ``root``; raises DumpError listing every problem."""
    dump, root = Path(dump), Path(root)
    problems = []
    try:
        session = json.loads((dump / SESSION).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DumpError([f"{SESSION} can't be read: {exc}."]) from exc
    problems += [f"{SESSION} {p}" for p in schemas.validate("session", session)]
    if problems:
        raise DumpError(problems)
    expected = f"ses_{session['date'].replace('-', '')}_{session['speaker'].replace('_', '')}"
    if session["id"] != expected:
        problems.append(f"{SESSION}: the id must be {expected} (date and speaker), not {session['id']}.")
    if not (root / "speakers" / session["speaker"] / "speaker.json").is_file():
        problems.append(f"Add speakers/{session['speaker']}/speaker.json, with the signed consent, before importing.")
    folder = root / "sessions" / session["id"]
    if (folder / SESSION).is_file():
        if json.loads((folder / SESSION).read_text(encoding="utf-8")) != session:
            problems.append(f"sessions/{session['id']}/session.json already exists and differs from the dump's.")
    rows = _read_sheet(dump)
    scripts = {}
    for path in (root / "scripts").glob("*.json"):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            scripts[doc["id"]] = {line["id"] for line in doc["lines"]}
        except (OSError, ValueError, KeyError):
            continue
    planned = []
    for row in rows:
        label = f"{SHEET} take {row.get('take') or '?'}"
        script = (row.get("script") or "").strip()
        if script not in scripts:
            problems.append(f"{label}: script {script or '(empty)'} is not in scripts/.")
            continue
        try:
            lines = parse_lines(row.get("lines") or "")
        except ValueError as exc:
            problems.append(f"{label}: {exc}.")
            continue
        unknown = [line for line in lines if line not in scripts[script]]
        if not lines or unknown:
            problems.append(f"{label}: " + (f"lines {', '.join(unknown)} are not in {script}." if unknown
                                             else "no lines given."))
            continue
        files = {key: (row.get(key) or "").strip() for key in ("mic", "face_csv", "face_video", *CAMERAS)}
        missing = [value for value in files.values() if value and not (dump / value).is_file()]
        if not files["mic"]:
            problems.append(f"{label}: no microphone file.")
        if files["face_csv"] and not files["face_video"]:
            problems.append(f"{label}: face_csv needs the iPhone's video (face_video) to be synced.")
        if missing:
            problems.append(f"{label}: missing {', '.join(missing)}.")
        attempt = (row.get("attempt") or "1").strip()
        planned.append({"row": row, "script": script, "lines": lines, "files": files,
                        "attempt": int(attempt) if attempt.isdigit() and int(attempt) > 0 else 1,
                        "notes": (row.get("notes") or "").strip()})
    if problems:
        raise DumpError(problems)

    import soundfile as sf

    folder.mkdir(parents=True, exist_ok=True)
    (folder / SESSION).write_text(json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")
    for name in (session.get("calibration") or {}).get("files", []):
        source = dump / name
        if source.is_file() and not (folder / name).is_file():
            _copy(source, folder / name)
    highest, imported = _existing_takes(root)
    created, skipped = [], []
    for plan in planned:
        mic = dump / plan["files"]["mic"]
        digest = sha256(mic)
        if digest in imported:
            skipped.append({"take": plan["row"].get("take"), "already": imported[digest]})
            continue
        highest += 1
        take_id = f"tk_{highest:04d}"
        take = folder / "takes" / take_id
        raw, checksums = {}, {}
        for key, value in plan["files"].items():
            if not value:
                continue
            source = dump / value
            stem = {"mic": "raw/audio_mic", "face_csv": "raw/face_iphone", "face_video": "raw/face_iphone"}
            target_name = stem.get(key, f"raw/{key}") + source.suffix.lower()
            checksums[target_name] = _copy(source, take / target_name)
            if key == "mic":
                raw["audio"] = target_name
            elif key in CAMERAS:
                raw.setdefault("cameras", {})[key] = target_name
            else:
                raw[key] = target_name
        doc = {"id": take_id, "session": session["id"], "speaker": session["speaker"], "script": plan["script"],
               "lines": plan["lines"], "attempt": plan["attempt"], "raw": raw, "checksums": checksums,
               "duration_s": round(float(sf.info(str(take / raw["audio"])).duration), 3),
               "status": "recorded", "pipeline_version": PIPELINE_VERSION}
        if plan["notes"]:
            doc["notes"] = plan["notes"]
        found = schemas.validate("take", doc)
        if found:
            raise DumpError([f"{take_id}: {p}" for p in found])
        (take / "take.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        imported[digest] = take_id
        created.append(take_id)
    return {"session": session["id"], "created": created, "skipped": skipped}
