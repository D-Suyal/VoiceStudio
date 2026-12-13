"""Checks between files (plan Track 5.2): do the files of a data folder agree?

Every referenced ID and file exists; taxonomy versions are known and labels
belong to them; times fall inside the take's audio; frame counts match its
duration; every script line of a take is covered; segments of one kind don't
overlap; raw files still match the checksums taken at import.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from lingo.core import taxonomy
from lingo.tts import script as script_mod
from lingo.validate.layout import SEGMENTS, DataRoot, Take

#: How far (seconds) a time may sit outside the audio before it is an error.
TIME_SLACK_S = 0.02
#: Frame-count tolerance against duration × fps.
FRAME_SLACK = 1
FACE_FPS = 60
BODY_FPS = 30
#: Status order; later statuses need more files.
STATUS_ORDER = ["recorded", "processed", "labelled", "approved"]


def _at_least(take: Take, status: str) -> bool:
    current = (take.doc or {}).get("status")
    return current in STATUS_ORDER and STATUS_ORDER.index(current) >= STATUS_ORDER.index(status)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def audio_seconds(path: Path) -> float | None:
    import soundfile as sf

    try:
        return float(sf.info(str(path)).duration)
    except Exception:  # noqa: BLE001 — reported by the caller
        return None


# ── Scripts, sessions, speakers ─────────────────────────────────────────────

def _gesture_vocabulary(data: DataRoot, name: str = "gestures.v1") -> dict | None:
    return data.taxonomy(name)


def check_gesture_cue(cue: str, gestures: dict) -> str | None:
    """Why ``cue`` (``type[:value]``) is not a valid gesture cue, or None."""
    kind, _, value = cue.partition(":")
    known = {g["id"]: g for g in gestures["gestures"]}
    if kind not in known:
        return f"unknown gesture type {kind!r}"
    if kind == "pointing" and value and value not in gestures.get("pointing_targets", ()):
        return f"unknown pointing target {value!r}"
    if kind == "emblem" and value and value not in gestures.get("emblem_signs", ()):
        return f"unknown emblem {value!r}"
    if kind == "counting" and value and not (value.isdigit() and 0 <= int(value) <= 10):
        return f"a count is 0–10, not {value!r}"
    return None


def check_scripts(data: DataRoot) -> None:
    gestures = _gesture_vocabulary(data)
    for script_id, doc in data.scripts.items():
        path = data.root / "scripts" / f"{script_id}.json"
        for problem in script_mod.problems(doc):
            data.report.error("script.invalid", path, str(problem))
        for line in doc["lines"]:
            cue = line.get("gesture_cue")
            why = check_gesture_cue(cue, gestures) if cue and gestures else None
            if why:
                data.report.error("script.gesture_cue", path, f"{line['id']}: {why}.")


def check_sessions(data: DataRoot) -> None:
    for session_id, doc in data.sessions.items():
        folder = data.session_folders[session_id]
        if doc["speaker"] not in data.speakers:
            data.report.error("session.speaker_missing", folder / "session.json",
                              f"Speaker {doc['speaker']} has no speakers/{doc['speaker']}/speaker.json.")
        for name in (doc.get("calibration") or {}).get("files", []):
            if not (folder / name).is_file():
                data.report.warning("session.calibration_missing", folder / "session.json",
                                    f"Calibration file {name} is missing; body capture needs it.")


# ── Takes ────────────────────────────────────────────────────────────────────

def _inside(take: Take, relative: str) -> Path | None:
    path = (take.folder / relative).resolve()
    return path if path.is_relative_to(take.folder.resolve()) else None


def _check_identity(data: DataRoot, take: Take) -> dict | None:
    doc, path = take.doc, take.folder / "take.json"
    if doc["session"] != take.session_folder.name:
        data.report.error("take.session_mismatch", path,
                          f"The take is in {take.session_folder.name} but names session {doc['session']}.")
    session = data.sessions.get(doc["session"])
    if session is None:
        data.report.error("take.session_missing", path, f"Session {doc['session']} has no session.json.")
    elif session["speaker"] != doc["speaker"]:
        data.report.error("take.speaker_mismatch", path,
                          f"The take names speaker {doc['speaker']} but its session is {session['speaker']}'s.")
    if doc["speaker"] not in data.speakers:
        data.report.error("take.speaker_missing", path, f"Speaker {doc['speaker']} has no speaker.json.")
    script = data.scripts.get(doc["script"])
    if script is None:
        data.report.error("take.script_missing", path, f"Script {doc['script']} is not in scripts/.")
        return None
    known = {line["id"] for line in script["lines"]}
    unknown = [line for line in doc["lines"] if line not in known]
    if unknown:
        data.report.error("take.line_unknown", path,
                          f"Lines {', '.join(unknown)} are not in script {doc['script']}.")
    if len(set(doc["lines"])) != len(doc["lines"]):
        data.report.error("take.line_repeated", path, "A line is listed twice.")
    return script


def verify_checksums(data: DataRoot, take: Take) -> None:
    """Re-hash the take's raw files against the checksums taken at import (slow on video)."""
    for relative, expected in ((take.doc or {}).get("checksums") or {}).items():
        full = _inside(take, relative)
        if full is not None and full.is_file() and sha256(full) != expected:
            data.report.error("raw.changed", take.folder / relative,
                              "The raw file changed since import. Raw recordings are never edited: restore it from the backup.")


def _check_raw(data: DataRoot, take: Take, verify_raw: bool) -> None:
    doc, path = take.doc, take.folder / "take.json"
    raw = doc["raw"]
    files = {key: value for key, value in raw.items() if isinstance(value, str)}
    files.update({f"cameras.{cam}": value for cam, value in (raw.get("cameras") or {}).items()})
    for key, relative in files.items():
        full = _inside(take, relative)
        if full is None:
            data.report.error("raw.outside", path, f"raw {key} ({relative}) points outside the take folder.")
        elif not full.is_file():
            data.report.error("raw.missing", path, f"raw {key} file {relative} is missing.")
    checksums = doc.get("checksums") or {}
    if not checksums:
        data.report.warning("raw.no_checksums", path,
                            "No checksums: changes to the raw recordings can't be detected. The import step adds them.")
    if verify_raw:
        verify_checksums(data, take)
    sync = doc.get("sync")
    sources = {"face_csv"} if "face_csv" in raw else set()
    sources |= set((raw.get("cameras") or {}).keys())
    if sync:
        unknown = sorted(set(sync["offsets_s"]) - sources)
        if unknown:
            data.report.error("sync.unknown_source", path, f"Sync offsets for {', '.join(unknown)}, which raw doesn't list.")
        missing = sorted(sources - set(sync["offsets_s"]))
        if missing:
            data.report.error("sync.offset_missing", path, f"No sync offset for {', '.join(missing)}.")
    elif sources and _at_least(take, "processed"):
        data.report.error("sync.missing", path, "The take is processed but its devices were never synced.")


def _times(data: DataRoot, path: Path, items: list[dict], label, duration: float | None,
           code: str, overlap_key=None) -> None:
    """Every item has start < end inside the audio; same-key items don't overlap."""
    for item in items:
        name = label(item)
        if item["end"] <= item["start"]:
            data.report.error(f"{code}.time_order", path, f"{name}: ends at {item['end']} s, not after its start {item['start']} s.")
        if duration is not None and item["end"] > duration + TIME_SLACK_S:
            data.report.error(f"{code}.time_outside", path,
                              f"{name}: ends at {item['end']} s, after the audio ends ({duration:.2f} s).")
    if overlap_key is None:
        return
    ordered = sorted(items, key=lambda i: i["start"])
    for index, item in enumerate(ordered):
        for later in ordered[index + 1:]:
            if later["start"] >= item["end"] - TIME_SLACK_S:
                break
            if overlap_key(item, later):
                data.report.error(f"{code}.overlap", path, f"{label(item)} and {label(later)} overlap.")


def _check_transcript(data: DataRoot, take: Take, duration: float | None) -> None:
    path = take.path("transcript")
    doc = data.load_json(path, "transcript")
    if doc is None:
        return
    lines = take.doc["lines"]
    ids = [s["id"] for s in doc["sentences"]]
    for sentence in doc["sentences"]:
        if sentence["id"] not in lines:
            data.report.error("transcript.line_unknown", path, f"{sentence['id']} is not one of the take's lines.")
        _times(data, path, sentence["words"], lambda w, s=sentence: f"{s['id']} word {w['w']!r}", None,
               "transcript.word", overlap_key=lambda a, b: True)
        for word in sentence["words"]:
            if word["start"] < sentence["start"] - TIME_SLACK_S or word["end"] > sentence["end"] + TIME_SLACK_S:
                data.report.error("transcript.word_outside", path,
                                  f"{sentence['id']} word {word['w']!r} lies outside its sentence.")
        if not sentence["words"]:
            data.report.error("transcript.no_words", path, f"{sentence['id']} has no word timings.")
    _times(data, path, doc["sentences"], lambda s: s["id"], duration, "transcript.sentence",
           overlap_key=lambda a, b: True)
    if len(set(ids)) != len(ids):
        data.report.error("transcript.line_repeated", path, "A sentence id appears twice.")
    missing = [line for line in lines if line not in ids]
    if missing:
        report = data.report.error if _at_least(take, "labelled") else data.report.warning
        report("transcript.line_missing", path, f"No timings for {', '.join(missing)}.")
    segments = take.folder / SEGMENTS
    absent = [i for i in ids if not (segments / f"{i}.wav").is_file()]
    if absent:
        report = data.report.error if _at_least(take, "labelled") else data.report.warning
        report("transcript.segment_missing", segments,
               f"No sentence audio for {', '.join(absent)} (voice training uses derived/segments/<line>.wav).")


def _check_emotion(data: DataRoot, take: Take, duration: float | None, role: str = "emotion") -> None:
    path = take.path(role)
    doc = data.load_json(path, "emotion")
    if doc is None:
        return
    vocabulary = data.taxonomy(doc["taxonomy"])
    if vocabulary is None:
        data.report.error("emotion.taxonomy_unknown", path, f"Taxonomy {doc['taxonomy']} doesn't exist.")
        known = None
    else:
        known = {e["id"] for e in vocabulary["emotions"]}
    lines = take.doc["lines"]
    seen = []
    for segment in doc["segments"]:
        if known is not None and segment["emotion"] not in known:
            data.report.error("emotion.unknown", path,
                              f"{segment['sentence']}: {segment['emotion']!r} is not in {doc['taxonomy']}.")
        if segment["sentence"] not in lines:
            data.report.error("emotion.line_unknown", path, f"{segment['sentence']} is not one of the take's lines.")
        seen.append(segment["sentence"])
    if len(set(seen)) != len(seen):
        data.report.error("emotion.line_repeated", path, "A sentence has two emotion labels.")
    _times(data, path, doc["segments"], lambda s: s["sentence"], duration, "emotion", overlap_key=lambda a, b: True)
    missing = [line for line in lines if line not in seen]
    if missing:
        report = data.report.error if _at_least(take, "labelled") else data.report.warning
        report("emotion.line_missing", path, f"No emotion label for {', '.join(missing)}.")


def _check_face(data: DataRoot, take: Take, duration: float | None) -> None:
    path = take.path("face")
    doc = data.load_json(path, "face")
    if doc is None:
        return
    channels = taxonomy.face_channels()
    if doc["channels"] != channels:
        data.report.error("face.channels", path,
                          f"The channels must be the {len(channels)} of arkit52.v1, in its order.")
    if doc["fps"] != FACE_FPS:
        data.report.error("face.fps", path, f"Face data is {FACE_FPS} fps, not {doc['fps']}.")
    if doc["start"] != 0:
        data.report.error("face.start", path, "Frame 0 must line up with time 0 of audio.wav (start 0).")
    frames = doc["frames"]
    if doc["frame_count"] != len(frames):
        data.report.error("face.frame_count_field", path,
                          f"frame_count says {doc['frame_count']} but there are {len(frames)} frames.")
    widths = {len(frame) for frame in frames}
    if widths - {len(doc["channels"])}:
        data.report.error("face.frame_width", path, f"Every frame needs {len(doc['channels'])} numbers.")
    if duration is not None:
        expected = round(duration * doc["fps"])
        if abs(len(frames) - expected) > FRAME_SLACK:
            data.report.error("face.frame_count", path,
                              f"{len(frames)} frames, but {duration:.2f} s of audio at {doc['fps']} fps needs {expected} (±{FRAME_SLACK}).")


def _check_gestures(data: DataRoot, take: Take, duration: float | None) -> None:
    path = take.path("gestures")
    doc = data.load_json(path, "gestures")
    if doc is None:
        return
    vocabulary = data.taxonomy(doc["taxonomy"])
    if vocabulary is None:
        data.report.error("gestures.taxonomy_unknown", path, f"Taxonomy {doc['taxonomy']} doesn't exist.")
    ids = [s["id"] for s in doc["segments"]]
    if len(set(ids)) != len(ids):
        data.report.error("gestures.id_repeated", path, "A gesture id appears twice.")
    for segment in doc["segments"]:
        if vocabulary is None:
            break
        cue = segment["type"] + {"pointing": f":{segment.get('target', '')}", "emblem": f":{segment.get('sign', '')}",
                                 "counting": f":{segment.get('count', '')}"}.get(segment["type"], "")
        why = check_gesture_cue(cue.rstrip(":"), vocabulary)
        if why:
            data.report.error("gestures.unknown", path, f"{segment['id']}: {why}.")
        needs = {"pointing": "target", "counting": "count", "emblem": "sign"}.get(segment["type"])
        if needs and needs not in segment:
            data.report.error("gestures.field_missing", path, f"{segment['id']}: a {segment['type']} gesture needs {needs}.")

    def same_hand(a: dict, b: dict) -> bool:
        return "both" in (a["hand"], b["hand"]) or a["hand"] == b["hand"]

    _times(data, path, doc["segments"], lambda s: s["id"], duration, "gestures", overlap_key=same_hand)


def parse_bvh(path: Path) -> dict:
    """Joint names, channel count, frame count, frame time and motion rows of a BVH file."""
    joints, channels, rows = [], 0, []
    frames = frame_time = None
    in_motion = False
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if in_motion:
            if line.startswith("Frames:"):
                frames = int(line.split(":", 1)[1])
            elif line.startswith("Frame Time:"):
                frame_time = float(line.split(":", 1)[1])
            else:
                rows.append(len(line.split()))
            continue
        head = line.split()
        if head[0] in ("ROOT", "JOINT"):
            joints.append(head[1])
        elif head[0] == "CHANNELS":
            channels += int(head[1])
        elif head[0] == "MOTION":
            in_motion = True
    return {"joints": joints, "channels": channels, "frames": frames, "frame_time": frame_time, "rows": rows}


def _check_body(data: DataRoot, take: Take, duration: float | None) -> None:
    path = take.path("body")
    try:
        bvh = parse_bvh(path)
    except (OSError, UnicodeDecodeError, ValueError, IndexError) as exc:
        data.report.error("body.unreadable", path, f"The BVH file can't be read: {exc}.")
        return
    bones = taxonomy.skeleton_bones()
    if sorted(bvh["joints"]) != sorted(bones):
        missing = sorted(set(bones) - set(bvh["joints"]))
        extra = sorted(set(bvh["joints"]) - set(bones))
        data.report.error("body.skeleton", path, "The joints must be skeleton.v1's bones."
                          + (f" Missing: {', '.join(missing[:6])}." if missing else "")
                          + (f" Not in the skeleton: {', '.join(extra[:6])}." if extra else ""))
    if bvh["frames"] is None or bvh["frame_time"] is None:
        data.report.error("body.no_motion", path, "The file has no MOTION section with Frames and Frame Time.")
        return
    if abs(bvh["frame_time"] - 1 / BODY_FPS) > 1e-3:
        data.report.error("body.fps", path, f"Body motion is {BODY_FPS} fps (Frame Time {1 / BODY_FPS:.7f}).")
    if len(bvh["rows"]) != bvh["frames"]:
        data.report.error("body.frame_count_field", path, f"Frames says {bvh['frames']} but there are {len(bvh['rows'])} rows.")
    if set(bvh["rows"]) - {bvh["channels"]}:
        data.report.error("body.frame_width", path, f"Every frame needs {bvh['channels']} values.")
    if duration is not None:
        expected = round(duration * BODY_FPS)
        if abs(len(bvh["rows"]) - expected) > FRAME_SLACK:
            data.report.error("body.frame_count", path,
                              f"{len(bvh['rows'])} frames, but {duration:.2f} s of audio at {BODY_FPS} fps needs {expected} (±{FRAME_SLACK}).")


def _check_review(data: DataRoot, take: Take) -> None:
    status, path = take.doc["status"], take.folder / "take.json"
    decision = (take.review or {}).get("decision")
    if status == "approved" and decision != "approved":
        data.report.error("review.missing", path, "The take is approved but review.json doesn't approve it.")
    if status == "rejected" and decision == "approved":
        data.report.error("review.contradicts", path, "The take is rejected but review.json approves it.")
    if decision == "approved" and status != "approved":
        data.report.warning("review.not_applied", path, f"review.json approves the take, but its status is {status}.")


def check_take(data: DataRoot, take: Take, verify_raw: bool = False) -> None:
    if take.doc is None:
        return
    _check_identity(data, take)
    _check_raw(data, take, verify_raw)
    duration = None
    if take.has("audio"):
        duration = audio_seconds(take.path("audio"))
        if duration is None:
            data.report.error("audio.unreadable", take.path("audio"), "derived/audio.wav can't be read.")
        elif take.doc.get("duration_s") is not None and abs(take.doc["duration_s"] - duration) > 0.05:
            data.report.warning("take.duration", take.folder / "take.json",
                                f"duration_s says {take.doc['duration_s']} s but audio.wav is {duration:.2f} s.")
    elif _at_least(take, "processed"):
        data.report.error("audio.missing", take.path("audio"), "The take is processed but has no derived/audio.wav.")
    if take.has("transcript"):
        _check_transcript(data, take, duration)
    elif _at_least(take, "labelled"):
        data.report.error("transcript.missing", take.path("transcript"), "A labelled take needs transcript.json.")
    if take.has("emotion"):
        _check_emotion(data, take, duration)
    elif _at_least(take, "labelled"):
        data.report.error("emotion.missing", take.path("emotion"), "A labelled take needs emotion.json.")
    if take.has("emotion_relabel"):
        _check_emotion(data, take, duration, role="emotion_relabel")
    if take.has("face"):
        _check_face(data, take, duration)
    if take.has("gestures"):
        _check_gestures(data, take, duration)
    if take.has("body"):
        _check_body(data, take, duration)
    if take.has("qc"):
        data.load_json(take.path("qc"), "qc")
    _check_review(data, take)


# ── Gesture library ─────────────────────────────────────────────────────────

_CLIP_FILE = re.compile(r"^g_\d{6}\.bvh$")


def check_library(data: DataRoot) -> None:
    folder = data.root / "library" / "gestures"
    index_path = folder / "index.json"
    if not index_path.is_file():
        return
    doc = data.load_json(index_path, "library-index")
    if doc is None:
        return
    vocabulary = _gesture_vocabulary(data)
    takes = {take.id for take in data.takes if take.doc is not None}
    seen = set()
    for clip in doc["clips"]:
        name = clip["id"]
        if name in seen:
            data.report.error("library.id_repeated", index_path, f"{name} appears twice.")
        seen.add(name)
        if not _CLIP_FILE.match(clip["file"]) or not (folder / clip["file"]).is_file():
            data.report.error("library.file_missing", index_path, f"{name}: {clip['file']} is missing.")
        if vocabulary and clip["type"] not in {g["id"] for g in vocabulary["gestures"]}:
            data.report.error("library.type_unknown", index_path, f"{name}: unknown gesture type {clip['type']!r}.")
        if clip.get("speaker") and clip["speaker"] not in data.speakers:
            data.report.error("library.speaker_missing", index_path, f"{name}: speaker {clip['speaker']} is unknown.")
        source = clip["source"]
        if source.get("take") not in takes:
            data.report.error("library.take_missing", index_path, f"{name}: source take {source.get('take')} doesn't exist.")
        if "start" in source and "end" in source and abs((source["end"] - source["start"]) - clip["duration_s"]) > 0.05:
            data.report.warning("library.duration", index_path, f"{name}: duration_s doesn't match its source times.")


def check(data: DataRoot, verify_raw: bool = False) -> None:
    """Every cross-check; ``verify_raw`` also re-hashes every raw recording (slow: about 50 GB per hour)."""
    check_scripts(data)
    check_sessions(data)
    for take in data.takes:
        check_take(data, take, verify_raw)
    check_library(data)
