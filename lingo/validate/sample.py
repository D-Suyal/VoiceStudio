"""A tiny synthetic data folder (plan Track 5.8): one good take, and ways to break it.

``build(folder)`` writes a complete, valid data folder: one speaker, one
session, one 3-second take of 3 script lines with every file of data-spec §6
(raw files with checksums, derived audio and sentence segments, transcript,
reviewed emotion labels and a second labeller's copy, face, body points, body
motion, gestures) and a one-clip gesture library. Everything is generated
(tones, smooth curves), so no real person's data is involved and nothing
binary is committed.

``BREAKAGES`` maps a name to a change that breaks the folder in one specific
way and the problem code validation must report for it. The tests build every
one of them; ``python -m lingo.validate sample <folder> --break <name>`` builds
one to try by hand.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
from collections.abc import Callable
from pathlib import Path

import numpy as np

from lingo.core import taxonomy
from lingo.core.paths import TAXONOMY_DIR

RATE = 48_000
SECONDS = 3.0
FACE_FPS, BODY_FPS = 60, 30
SPEAKER, SESSION, TAKE, SCRIPT = "spk_001", "ses_20261215_spk001", "tk_0001", "scr_0001"
LINES = [
    {"id": "l01", "text": "आज हम loops सीखेंगे।", "emotion": "explaining", "intensity": 2, "gesture_cue": "beat",
     "span": (0.20, 0.90), "words": [("आज", 0.20, 0.40), ("हम", 0.42, 0.55), ("loops", 0.57, 0.90, "en")]},
    {"id": "l02", "text": "समझ आया?", "emotion": "questioning", "intensity": 2, "gesture_cue": "pointing:viewer",
     "span": (1.10, 1.90), "words": [("समझ", 1.10, 1.45), ("आया", 1.50, 1.90)]},
    {"id": "l03", "text": "शाबाश!", "emotion": "praising", "intensity": 3, "gesture_cue": "emblem:thumbs_up",
     "span": (2.10, 2.80), "words": [("शाबाश", 2.10, 2.80)]},
]


def _write_json(path: Path, doc: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _audio() -> np.ndarray:
    rng = np.random.default_rng(7)
    t = np.arange(int(SECONDS * RATE)) / RATE
    audio = rng.normal(0, 1e-4, len(t))
    for line in LINES:
        start, end = line["span"]
        inside = (t >= start) & (t < end)
        envelope = np.sin(np.pi * (t[inside] - start) / (end - start))
        voice = sum(np.sin(2 * np.pi * 180 * k * t[inside]) / k for k in (1, 2, 3))
        audio[inside] += 0.25 * envelope * voice
    return audio.astype(np.float32)


def _face_frames(count: int) -> list[list[float]]:
    shapes = len(taxonomy.load("arkit52.v1")["blendshapes"])
    angles = len(taxonomy.face_channels()) - shapes
    t = np.arange(count) / FACE_FPS
    blend = 0.3 + 0.2 * np.sin(2 * np.pi * 1.3 * t[:, None] + np.arange(shapes)[None, :] * 0.4)
    turn = 5.0 * np.sin(2 * np.pi * 0.5 * t[:, None] + np.arange(angles)[None, :])
    return np.round(np.hstack([blend, turn]), 4).tolist()


def _bvh(frames: int) -> str:
    bones = taxonomy.load("skeleton.v1")["bones"]
    children: dict[str | None, list[str]] = {}
    for bone in bones:
        children.setdefault(bone["parent"], []).append(bone["name"])
    lines, channels = ["HIERARCHY"], 0

    def joint(name: str, depth: int, root: bool) -> None:
        nonlocal channels
        pad = "  " * depth
        lines.append(f"{pad}{'ROOT' if root else 'JOINT'} {name}")
        lines.append(f"{pad}{{")
        lines.append(f"{pad}  OFFSET 0.00 {1.0 if root else 0.1:.2f} 0.00")
        if root:
            lines.append(f"{pad}  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation")
            channels += 6
        else:
            lines.append(f"{pad}  CHANNELS 3 Zrotation Xrotation Yrotation")
            channels += 3
        for child in children.get(name, []):
            joint(child, depth + 1, False)
        if not children.get(name):
            lines.append(f"{pad}  End Site")
            lines.append(f"{pad}  {{")
            lines.append(f"{pad}    OFFSET 0.00 0.05 0.00")
            lines.append(f"{pad}  }}")
        lines.append(f"{pad}}}")

    joint(children[None][0], 0, True)
    lines += ["MOTION", f"Frames: {frames}", f"Frame Time: {1 / BODY_FPS:.7f}"]
    for frame in range(frames):
        sway = 2.0 * np.sin(2 * np.pi * frame / BODY_FPS)
        values = [0.0, 1.0, 0.0] + [round(float(sway), 3)] * (channels - 3)
        lines.append(" ".join(f"{v:.3f}" for v in values))
    return "\n".join(lines) + "\n"


def _body_points(frames: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(3)
    pose = rng.uniform(-0.5, 0.5, (33, 3))
    sway = 0.02 * np.sin(2 * np.pi * np.arange(frames) / BODY_FPS)[:, None, None]
    body = np.concatenate([pose[None] + sway, np.full((frames, 33, 1), 0.95)], axis=2)
    hand = np.concatenate([rng.uniform(-0.1, 0.1, (frames, 21, 3)), np.full((frames, 21, 1), 0.9)], axis=2)
    return {"body": body.astype(np.float32), "left_hand": hand.astype(np.float32),
            "right_hand": hand.copy().astype(np.float32)}


def _face_csv(frames: list[list[float]]) -> str:
    names = [n[0].upper() + n[1:] for n in taxonomy.load("arkit52.v1")["blendshapes"]]
    header = ["Timecode", "BlendshapeCount", *names, "HeadYaw", "HeadPitch", "HeadRoll",
              "LeftEyeYaw", "LeftEyePitch", "LeftEyeRoll", "RightEyeYaw", "RightEyePitch", "RightEyeRoll"]
    rows = [",".join(header)]
    for index, frame in enumerate(frames):
        stamp = f"00:00:{index // FACE_FPS:02d}:{index % FACE_FPS:02d}.000"
        shapes, angles = frame[:52], frame[52:]
        values = shapes + angles[:3] + [angles[3], angles[4], 0.0, angles[5], angles[6], 0.0]
        rows.append(",".join([stamp, "61", *(f"{v:.4f}" for v in values)]))
    return "\n".join(rows) + "\n"


def build(folder: Path | str) -> Path:
    """Write the good sample data folder (replacing ``folder``); returns it."""
    import soundfile as sf

    root = Path(folder)
    if root.exists():
        # Manifests are read-only (lingo.validate.manifests): make them writable to remove them.
        shutil.rmtree(root, onerror=lambda func, path, _exc: (os.chmod(path, stat.S_IWRITE), func(path)))
    for path in TAXONOMY_DIR.glob("*.json"):
        target = root / "taxonomies" / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    _write_json(root / "scripts" / f"{SCRIPT}.json", {
        "id": SCRIPT, "kind": "coverage", "title": "Sample", "language": "hi-en",
        "lines": [{k: line[k] for k in ("id", "text", "emotion", "intensity", "gesture_cue")} for line in LINES]})
    speaker = root / "speakers" / SPEAKER
    _write_json(speaker / "speaker.json", {
        "id": SPEAKER, "display_name": "Sample teacher", "languages": ["hi", "en"], "handedness": "right",
        "consent": {"file": "consent/release_sample.txt", "signed": "2026-12-10",
                    "covers": ["voice", "face", "body_motion", "model_training", "commercial_use_of_outputs"]}})
    (speaker / "consent").mkdir(parents=True)
    (speaker / "consent" / "release_sample.txt").write_text("SAMPLE ONLY: not a real release.\n", encoding="utf-8")
    session = root / "sessions" / SESSION
    cameras = ["cam_a", "cam_b", "cam_c"]
    _write_json(session / "session.json", {
        "id": SESSION, "speaker": SPEAKER, "date": "2026-12-15", "room": "Sample room",
        "devices": {"mic": {"model": "sample", "sample_rate": RATE, "bit_depth": 24},
                    "iphone": {"model": "sample", "app": "Live Link Face", "mode": "ARKit", "fps": FACE_FPS},
                    "cameras": [{"id": c, "position": "front", "fps": 60, "resolution": "1920x1080"} for c in cameras]},
        "calibration": {"board": "ChArUco 7x5", "files": [f"calibration/{c}.mp4" for c in cameras]}})
    for camera in cameras:
        (session / "calibration").mkdir(parents=True, exist_ok=True)
        (session / "calibration" / f"{camera}.mp4").write_bytes(b"sample calibration video")

    take = session / "takes" / TAKE
    audio = _audio()
    (take / "raw").mkdir(parents=True)
    (take / "derived" / "segments").mkdir(parents=True)
    sf.write(take / "raw" / "audio_mic.wav", audio, RATE, subtype="PCM_24")
    sf.write(take / "derived" / "audio.wav", audio, RATE, subtype="PCM_24")
    for line in LINES:
        start, end = line["span"]
        sf.write(take / "derived" / "segments" / f"{line['id']}.wav",
                 audio[int(start * RATE):int(end * RATE)], RATE, subtype="PCM_24")
    face_frames = _face_frames(int(SECONDS * FACE_FPS))
    (take / "raw" / "face_iphone.csv").write_text(_face_csv(face_frames), encoding="utf-8")
    (take / "raw" / "face_iphone.mov").write_bytes(b"sample face video")
    for camera in cameras:
        (take / "raw" / f"{camera}.mp4").write_bytes(f"sample {camera} video".encode())
    raw = {"audio": "raw/audio_mic.wav", "face_csv": "raw/face_iphone.csv", "face_video": "raw/face_iphone.mov",
           "cameras": {c: f"raw/{c}.mp4" for c in cameras}}
    files = [raw["audio"], raw["face_csv"], raw["face_video"], *raw["cameras"].values()]
    _write_json(take / "take.json", {
        "id": TAKE, "session": SESSION, "speaker": SPEAKER, "script": SCRIPT,
        "lines": [line["id"] for line in LINES], "attempt": 1, "raw": raw,
        "checksums": {f: _sha(take / f) for f in files},
        "sync": {"method": "clap+xcorr", "reference": "audio",
                 "offsets_s": {"face_csv": -0.412, "cam_a": 1.087, "cam_b": 1.093, "cam_c": 1.101},
                 "max_error_ms": 6},
        "duration_s": SECONDS, "status": "labelled", "pipeline_version": "0.1.0"})
    _write_json(take / "derived" / "transcript.json", {
        "format": "lingo.transcript/1", "language": "hi-en",
        "sentences": [{"id": line["id"], "start": line["span"][0], "end": line["span"][1], "text": line["text"],
                       "spoken": line["text"],
                       "words": [{"w": w[0], "start": w[1], "end": w[2], **({"lang": w[3]} if len(w) > 3 else {})}
                                 for w in line["words"]]} for line in LINES]})
    emotion = {"format": "lingo.emotion/1", "taxonomy": "emotions.v1",
               "segments": [{"sentence": line["id"], "start": line["span"][0], "end": line["span"][1],
                             "emotion": line["emotion"], "intensity": line["intensity"], "source": "directed",
                             "review": "confirmed"} for line in LINES]}
    _write_json(take / "derived" / "emotion.json", emotion)
    _write_json(take / "derived" / "emotion.relabel.json", emotion)
    _write_json(take / "derived" / "face.json", {
        "format": "lingo.face/1", "fps": FACE_FPS, "start": 0.0, "frame_count": len(face_frames),
        "channels": taxonomy.face_channels(), "units": {"blendshapes": "0..1", "angles": "degrees"},
        "frames": face_frames})
    body_frames = int(SECONDS * BODY_FPS)
    np.savez(take / "derived" / "body_points.npz", **_body_points(body_frames))
    (take / "derived" / "body.bvh").write_text(_bvh(body_frames), encoding="utf-8")
    _write_json(take / "derived" / "gestures.json", {
        "format": "lingo.gestures/1", "taxonomy": "gestures.v1", "annotator": "ann_01", "reviewed_by": "rev_01",
        "segments": [{"id": "g1", "start": 0.30, "end": 0.80, "type": "beat", "hand": "both", "library": False},
                     {"id": "g2", "start": 1.20, "end": 1.80, "type": "pointing", "hand": "right",
                      "target": "viewer", "library": True}]})
    library = root / "library" / "gestures"
    library.mkdir(parents=True)
    (library / "g_000001.bvh").write_text(_bvh(18), encoding="utf-8")
    _write_json(library / "index.json", {"version": 1, "clips": [
        {"id": "g_000001", "file": "g_000001.bvh", "type": "pointing", "hand": "right", "duration_s": 0.6,
         "emotion": "questioning", "speaker": SPEAKER, "source": {"take": TAKE, "start": 1.2, "end": 1.8}}]})
    return root


# ── Breakages: one problem each, and the code that must report it ──────────

def _take(root: Path) -> Path:
    return root / "sessions" / SESSION / "takes" / TAKE


def _edit(path: Path, change: Callable[[dict], None]) -> None:
    doc = json.loads(path.read_text(encoding="utf-8"))
    change(doc)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")


def _face(root: Path, change: Callable[[dict], None]) -> None:
    _edit(_take(root) / "derived" / "face.json", change)


def _rewrite_audio(path: Path, change: Callable[[np.ndarray], None]) -> None:
    import soundfile as sf

    audio, rate = sf.read(str(path), dtype="float32")
    change(audio)
    sf.write(str(path), audio, rate, subtype="PCM_24")


def _drop_face_frames(doc: dict) -> None:
    doc["frames"] = doc["frames"][:-30]
    doc["frame_count"] = len(doc["frames"])


def _freeze_face(doc: dict) -> None:
    doc["frames"][60:90] = [doc["frames"][60]] * 30


def _low_confidence(root: Path) -> None:
    path = _take(root) / "derived" / "body_points.npz"
    arrays = dict(np.load(path))
    arrays["body"][:20, :, 3] = 0.2
    np.savez(path, **arrays)


def _clip(audio: np.ndarray) -> None:
    audio[1000:1100] = 1.0


def _overlap_sentence(doc: dict) -> None:
    doc["sentences"][1]["start"] = 0.5
    doc["sentences"][1]["words"][0]["start"] = 0.5


def _duplicate_take(root: Path) -> None:
    shutil.copytree(_take(root), _take(root).parent / "tk_0002")


BREAKAGES: dict[str, tuple[Callable[[Path], None], str]] = {
    "script_missing": (lambda r: (r / "scripts" / f"{SCRIPT}.json").unlink(), "take.script_missing"),
    "line_unknown": (lambda r: _edit(_take(r) / "take.json", lambda d: d["lines"].append("l99")), "take.line_unknown"),
    "raw_edited": (lambda r: (_take(r) / "raw" / "cam_a.mp4").write_bytes(b"edited"), "raw.changed"),
    "raw_missing": (lambda r: (_take(r) / "raw" / "cam_b.mp4").unlink(), "raw.missing"),
    "not_json": (lambda r: (_take(r) / "take.json").write_text("{oops", encoding="utf-8"), "file.not_json"),
    "schema": (lambda r: _edit(_take(r) / "take.json", lambda d: d.update(status="done")), "file.schema"),
    "emotion_unknown": (lambda r: _edit(_take(r) / "derived" / "emotion.json",
                                        lambda d: d["segments"][0].update(emotion="angry")), "emotion.unknown"),
    "emotion_outside_audio": (lambda r: _edit(_take(r) / "derived" / "emotion.json",
                                              lambda d: d["segments"][2].update(end=9.0)), "emotion.time_outside"),
    "emotion_taxonomy": (lambda r: _edit(_take(r) / "derived" / "emotion.json",
                                         lambda d: d.update(taxonomy="emotions.v9")), "emotion.taxonomy_unknown"),
    "emotion_line_missing": (lambda r: _edit(_take(r) / "derived" / "emotion.json",
                                             lambda d: d["segments"].pop()), "emotion.line_missing"),
    "emotion_unreviewed": (lambda r: _edit(_take(r) / "derived" / "emotion.json",
                                           lambda d: d["segments"][1].update(review="pending")), "qc.labels"),
    "transcript_overlap": (lambda r: _edit(_take(r) / "derived" / "transcript.json", _overlap_sentence),
                           "transcript.sentence.overlap"),
    "segment_missing": (lambda r: (_take(r) / "derived" / "segments" / "l02.wav").unlink(),
                        "transcript.segment_missing"),
    "face_frame_count": (lambda r: _face(r, _drop_face_frames), "face.frame_count"),
    "face_channels": (lambda r: _face(r, lambda d: d["channels"].reverse()), "face.channels"),
    "face_frozen": (lambda r: _face(r, _freeze_face), "qc.face"),
    "gesture_overlap": (lambda r: _edit(_take(r) / "derived" / "gestures.json",
                                        lambda d: d["segments"][1].update(start=0.5, hand="both")), "gestures.overlap"),
    "gesture_field_missing": (lambda r: _edit(_take(r) / "derived" / "gestures.json",
                                              lambda d: d["segments"][1].pop("target")), "gestures.field_missing"),
    "body_skeleton": (lambda r: (_take(r) / "derived" / "body.bvh").write_text(
        (_take(r) / "derived" / "body.bvh").read_text(encoding="utf-8").replace("JOINT Neck", "JOINT Nek"),
        encoding="utf-8"), "body.skeleton"),
    "body_low_confidence": (_low_confidence, "qc.body"),
    "audio_clipping": (lambda r: _rewrite_audio(_take(r) / "derived" / "audio.wav", _clip), "qc.audio"),
    "sync_error": (lambda r: _edit(_take(r) / "take.json", lambda d: d["sync"].update(max_error_ms=40)), "qc.sync"),
    "consent_scope": (lambda r: _edit(r / "speakers" / SPEAKER / "speaker.json",
                                      lambda d: d["consent"]["covers"].remove("face")), "consent.scope"),
    "consent_after_recording": (lambda r: _edit(r / "speakers" / SPEAKER / "speaker.json",
                                                lambda d: d["consent"].update(signed="2026-12-20")),
                                "consent.after_recording"),
    "consent_withdrawn": (lambda r: _edit(r / "speakers" / SPEAKER / "speaker.json",
                                          lambda d: d["consent"].update(withdrawn="2026-12-30")),
                          "consent.withdrawn_take"),
    "consent_release_missing": (lambda r: (r / "speakers" / SPEAKER / "consent" / "release_sample.txt").unlink(),
                                "consent.release_missing"),
    "library_take_missing": (lambda r: _edit(r / "library" / "gestures" / "index.json",
                                             lambda d: d["clips"][0]["source"].update(take="tk_9999")),
                             "library.take_missing"),
    "duplicate_take": (_duplicate_take, "take.duplicate_id"),
}


def build_broken(folder: Path | str, name: str) -> Path:
    root = build(folder)
    BREAKAGES[name][0](root)
    return root
