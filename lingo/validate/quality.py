"""Signal quality (plan Track 5.3): measure a take and write ``derived/qc.json``.

Each check reports its measurements, the limit and ``pass``; a check whose
input file doesn't exist is ``skipped``. The take passes when every check that
ran passes. Limits from docs/lingo/data-spec.md §6.11 where it gives them;
the others (marked "pilot") are first values, to be confirmed on the pilot
recording.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path

import numpy as np

from lingo.core import taxonomy
from lingo.validate.layout import DataRoot, Take

LIMITS = {
    "clip_level": 0.999,          # a sample this close to full scale is clipped
    "clipped_samples": 10,        # more clipped samples than this fail the take
    "noise_floor_dbfs": -50.0,    # pilot: quietest 10 % of 50 ms windows
    "min_sample_rate": 44_100,
    "sync_ms": 16.0,              # data-spec §6.11
    "face_dropped_pct": 1.0,      # data-spec §6.11
    "face_frozen_pct": 1.0,       # pilot: runs of >= 3 identical frames
    "face_out_of_range_pct": 0.5,  # pilot
    "face_angle_deg": 90.0,
    "body_low_confidence_pct": 5.0,  # data-spec §6.11
    "confidence": 0.5,
    "hand_occluded_pct": 20.0,    # pilot: above this, gestures are poorly captured
    "bone_cv_pct": 10.0,          # pilot: arm segment length variation
    "word_min_s": 0.04, "word_max_s": 2.5,
    "plausible_words_pct": 90.0,  # pilot
    # Aligner confidence (lingo.data.align), measured on the 144 listening-test takes:
    # right text 0.93-0.95 mean (lowest 0.49, a take Whisper also heard garbled);
    # another line's text 0.18 mean, never above 0.38.
    "word_score_mean": 0.5,
    "word_score_doubtful": 0.2,
}
FROZEN_RUN = 3
#: MediaPipe pose landmarks (body_points.npz "body"): shoulder, elbow, wrist per side.
ARM_SEGMENTS = {"left_upper_arm": (11, 13), "left_forearm": (13, 15),
                "right_upper_arm": (12, 14), "right_forearm": (14, 16)}


def _db(value: float) -> float:
    return round(20 * math.log10(value), 1) if value > 0 else -120.0


def check_audio(path: Path, expected_rate: int | None = None) -> dict:
    import soundfile as sf

    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    clipped = int(np.count_nonzero(np.abs(audio) >= LIMITS["clip_level"]))
    window = max(1, int(0.05 * rate))
    frames = mono[: len(mono) // window * window].reshape(-1, window) if len(mono) >= window else mono[None, :]
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    floor = _db(float(np.percentile(rms, 10))) if rms.size else -120.0
    problems = []
    if clipped > LIMITS["clipped_samples"]:
        problems.append(f"{clipped} clipped samples")
    if floor > LIMITS["noise_floor_dbfs"]:
        problems.append(f"noise floor {floor} dBFS is above {LIMITS['noise_floor_dbfs']} dBFS")
    if rate < LIMITS["min_sample_rate"]:
        problems.append(f"sample rate {rate} Hz is too low")
    if expected_rate and rate != expected_rate:
        problems.append(f"sample rate {rate} Hz, but the session's microphone is set to {expected_rate} Hz")
    return {"pass": not problems, "message": "; ".join(problems), "sample_rate": rate,
            "peak_dbfs": _db(peak), "clipped_samples": clipped, "clipping": clipped > LIMITS["clipped_samples"],
            "noise_floor_dbfs": floor, "limit_noise_floor_dbfs": LIMITS["noise_floor_dbfs"]}


def check_sync(take: Take) -> dict:
    sync = (take.doc or {}).get("sync")
    if not sync:
        return {"pass": True, "skipped": True, "message": "No other devices to sync (audio only)."}
    error = sync["max_error_ms"]
    ok = error <= LIMITS["sync_ms"]
    return {"pass": ok, "max_error_ms": error, "limit_ms": LIMITS["sync_ms"],
            "message": "" if ok else f"devices are {error} ms apart; the limit is {LIMITS['sync_ms']} ms"}


def _timecode_frames(text: str, fps: int = 60) -> float | None:
    """'HH:MM:SS:FF.fff' (Live Link Face) as a frame number."""
    try:
        hours, minutes, seconds, frames = text.strip().split(":")
        return ((int(hours) * 60 + int(minutes)) * 60 + int(seconds)) * fps + float(frames)
    except ValueError:
        return None


def raw_face_gaps(path: Path, fps: int = 60) -> tuple[int, int] | None:
    """(frames present, frames missing) from a Live Link Face CSV's timecodes."""
    import csv

    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.reader(handle))
    except (OSError, UnicodeDecodeError):
        return None
    if len(rows) < 2 or rows[0][0] != "Timecode":
        return None
    stamps = [_timecode_frames(row[0], fps) for row in rows[1:] if row]
    if any(s is None for s in stamps):
        return None
    missing = sum(max(0, round(b - a) - 1) for a, b in zip(stamps, stamps[1:]))
    return len(stamps), missing


def check_face(take: Take) -> dict:
    doc = json.loads(take.path("face").read_text(encoding="utf-8"))
    frames = np.asarray(doc["frames"], dtype=np.float64)
    count = len(frames)
    if count == 0:
        return {"pass": False, "message": "face.json has no frames"}
    shapes = len(taxonomy.load("arkit52.v1")["blendshapes"])
    blend, angles = frames[:, :shapes], frames[:, shapes:]
    finite = np.isfinite(frames).all(axis=1)
    dropped = int(np.count_nonzero(~finite))
    raw = (take.doc or {}).get("raw", {}).get("face_csv")
    gaps = raw_face_gaps(take.folder / raw) if raw else None
    if gaps:
        dropped += gaps[1]
    total = count + (gaps[1] if gaps else 0)
    out = ((blend < -1e-3) | (blend > 1 + 1e-3)).any(axis=1) | (np.abs(angles) > LIMITS["face_angle_deg"]).any(axis=1)
    out_of_range = int(np.count_nonzero(out & finite))
    same = np.all(np.diff(blend, axis=0) == 0, axis=1)  # frame i+1 equals frame i
    frozen, run = 0, 0
    for equal in same:
        run = run + 1 if equal else 0
        if run == FROZEN_RUN - 1:
            frozen += FROZEN_RUN
        elif run >= FROZEN_RUN:
            frozen += 1
    pct = {"dropped_frames_pct": 100 * dropped / total, "frozen_frames_pct": 100 * frozen / count,
           "out_of_range_frames_pct": 100 * out_of_range / count}
    problems = []
    if pct["dropped_frames_pct"] > LIMITS["face_dropped_pct"]:
        problems.append(f"{pct['dropped_frames_pct']:.1f}% dropped frames (limit {LIMITS['face_dropped_pct']}%)")
    if pct["frozen_frames_pct"] > LIMITS["face_frozen_pct"]:
        problems.append(f"{pct['frozen_frames_pct']:.1f}% frozen frames (limit {LIMITS['face_frozen_pct']}%): tracking stalled")
    if pct["out_of_range_frames_pct"] > LIMITS["face_out_of_range_pct"]:
        problems.append(f"{pct['out_of_range_frames_pct']:.1f}% of frames have values out of range")
    return {"pass": not problems, "message": "; ".join(problems), **{k: round(v, 2) for k, v in pct.items()},
            "limit_pct": LIMITS["face_dropped_pct"]}


def check_body(take: Take) -> dict:
    data = np.load(take.path("body_points"))
    for key in ("body", "left_hand", "right_hand"):
        if key not in data:
            return {"pass": False, "message": f"body_points.npz has no {key!r} array"}
    body, left, right = data["body"], data["left_hand"], data["right_hand"]
    if body.ndim != 3 or body.shape[1:] != (33, 4) or left.shape[1:] != (21, 4) or right.shape[1:] != (21, 4):
        return {"pass": False, "message": "body_points.npz arrays must be frames×33×4 (body) and frames×21×4 (hands)"}
    frames = len(body)
    if frames == 0:
        return {"pass": False, "message": "body_points.npz has no frames"}
    limit = LIMITS["confidence"]
    low = body[:, :, 3].mean(axis=1) < limit
    hands = (left[:, :, 3].mean(axis=1) < limit) | (right[:, :, 3].mean(axis=1) < limit)
    good = ~low
    jitter = float(np.median(np.linalg.norm(np.diff(body[good][:, :, :3], n=2, axis=0), axis=2))) if good.sum() > 2 else None
    bones = {}
    for name, (a, b) in ARM_SEGMENTS.items():
        lengths = np.linalg.norm(body[good, a, :3] - body[good, b, :3], axis=1)
        if len(lengths) > 1 and lengths.mean() > 0:
            bones[name] = round(float(100 * lengths.std() / lengths.mean()), 1)
    pct = {"low_confidence_frames_pct": round(100 * float(low.mean()), 2),
           "hand_occlusion_pct": round(100 * float(hands.mean()), 2)}
    problems = []
    if pct["low_confidence_frames_pct"] > LIMITS["body_low_confidence_pct"]:
        problems.append(f"{pct['low_confidence_frames_pct']}% of frames have low tracking confidence "
                        f"(limit {LIMITS['body_low_confidence_pct']}%)")
    if pct["hand_occlusion_pct"] > LIMITS["hand_occluded_pct"]:
        problems.append(f"hands hidden in {pct['hand_occlusion_pct']}% of frames (limit {LIMITS['hand_occluded_pct']}%)")
    wobbly = {name: cv for name, cv in bones.items() if cv > LIMITS["bone_cv_pct"]}
    if wobbly:
        problems.append("arm lengths change: " + ", ".join(f"{n} {cv}%" for n, cv in wobbly.items())
                        + f" (limit {LIMITS['bone_cv_pct']}%): check the camera calibration")
    return {"pass": not problems, "message": "; ".join(problems), **pct, "limit_pct": LIMITS["body_low_confidence_pct"],
            "bone_length_cv_pct": bones, "jitter": round(jitter, 5) if jitter is not None else None}


def check_transcript(take: Take) -> dict:
    doc = json.loads(take.path("transcript").read_text(encoding="utf-8"))
    words = [w for s in doc["sentences"] for w in s["words"]]
    lines = set(take.doc["lines"])
    covered = {s["id"] for s in doc["sentences"]} & lines
    plausible = [w for w in words if LIMITS["word_min_s"] <= w["end"] - w["start"] <= LIMITS["word_max_s"]]
    score = round(len(plausible) / len(words), 3) if words else 0.0
    problems = []
    if covered != lines:
        problems.append(f"{len(lines - covered)} lines have no timings")
    if 100 * score < LIMITS["plausible_words_pct"]:
        problems.append(f"only {100 * score:.0f}% of word timings are plausible: the alignment probably failed")
    scored = [(s["id"], w) for s in doc["sentences"] for w in s["words"] if "score" in w]
    mean = round(float(np.mean([w["score"] for _, w in scored])), 3) if scored else None
    doubtful = [f"{line}:{w['w']}" for line, w in scored if w["score"] < LIMITS["word_score_doubtful"]]
    if mean is not None and mean < LIMITS["word_score_mean"]:
        problems.append(f"the aligner is unsure of the words (mean confidence {mean}): check the transcript "
                        f"matches what was said ({', '.join(doubtful[:8])})")
    return {"pass": not problems, "message": "; ".join(problems), "alignment_score": score,
            "word_score_mean": mean, "doubtful_words": doubtful,
            "lines_covered": len(covered), "lines": len(lines)}


def check_labels(take: Take) -> dict:
    result = {"emotion_reviewed": None, "gestures_reviewed": None}
    problems = []
    if take.has("emotion"):
        doc = json.loads(take.path("emotion").read_text(encoding="utf-8"))
        pending = [s["sentence"] for s in doc["segments"] if s.get("review") not in ("confirmed", "changed")]
        result["emotion_reviewed"] = not pending
        if pending:
            problems.append(f"emotion labels not reviewed: {', '.join(pending)}")
    if take.has("gestures"):
        doc = json.loads(take.path("gestures").read_text(encoding="utf-8"))
        result["gestures_reviewed"] = bool(doc.get("reviewed_by"))
        if not result["gestures_reviewed"]:
            problems.append("gesture labels have no reviewer (reviewed_by)")
    if result["emotion_reviewed"] is None and result["gestures_reviewed"] is None:
        return {"pass": True, "skipped": True, "message": "No labels yet."}
    return {"pass": not problems, "message": "; ".join(problems), **result}


def _skip(message: str) -> dict:
    return {"pass": True, "skipped": True, "message": message}


def measure(data: DataRoot, take: Take) -> dict:
    """The take's qc document (data-spec §6.11); reads only, writes nothing."""
    session = data.sessions.get((take.doc or {}).get("session", ""), {})
    rate = (((session.get("devices") or {}).get("mic") or {}).get("sample_rate"))
    checks = {}
    audio = take.path("audio") if take.has("audio") else None
    if audio is None and (take.doc or {}).get("raw", {}).get("audio"):
        candidate = take.folder / take.doc["raw"]["audio"]
        audio = candidate if candidate.is_file() else None
    runs = [
        ("audio", lambda: check_audio(audio, rate) if audio else _skip("No audio.")),
        ("sync", lambda: check_sync(take)),
        ("face", lambda: check_face(take) if take.has("face") else _skip("No face.json.")),
        ("body", lambda: check_body(take) if take.has("body_points") else _skip("No body_points.npz.")),
        ("transcript", lambda: check_transcript(take) if take.has("transcript") else _skip("No transcript.json.")),
        ("labels", lambda: check_labels(take)),
    ]
    for name, run in runs:
        try:
            checks[name] = run()
        except Exception as exc:  # noqa: BLE001 — a file that can't be measured fails its check
            checks[name] = {"pass": False, "message": f"can't be measured: {type(exc).__name__}: {exc}"}
    return {"pass": all(c["pass"] for c in checks.values()),
            "checked_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "checks": checks}


def write(data: DataRoot, take: Take) -> dict:
    qc = measure(data, take)
    take.path("qc").parent.mkdir(parents=True, exist_ok=True)
    take.path("qc").write_text(json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8")
    return qc


def problems(data: DataRoot, take: Take, qc: dict) -> None:
    """Failed checks as report errors on the take."""
    for name, check in qc["checks"].items():
        if not check["pass"]:
            data.report.error(f"qc.{name}", take.path("qc"), f"{name}: {check.get('message') or 'failed'}.")
