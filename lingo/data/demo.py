"""A synthetic recording day, to try and test the preparation pipeline.

``build(dump, root)`` writes a dump like the one an operator copies off the
devices (data-spec §8: microphone, iPhone CSV and video, three cameras,
calibration), for two takes, and a data folder with the speaker and script
those takes need. Every device starts at a different, known moment, so the
sync can be checked against the truth (``TRUTH``); the face CSV follows a known
curve, so the imported face can be checked too. Nothing in it is a real
person: tones, noise and generated curves.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from lingo.core import taxonomy
from lingo.data import ingest, media
from lingo.validate import sample

RATE = 48_000
SECONDS = 14.0
CLAP_S = 1.0
VIDEO_TIMECODE_S = 10 * 3600 + 21 * 60 + 4.0  # 10:21:04:00
#: device time = audio time + offset (seconds), per take.
TRUTH = [
    {"face_video": 0.250, "csv_after_video": 0.100, "cam_a": 1.087, "cam_b": 1.093, "cam_c": -0.412},
    {"face_video": 0.610, "csv_after_video": 0.050, "cam_a": 0.540, "cam_b": 0.552, "cam_c": 0.731},
]


def face_value(t: np.ndarray, channel: int) -> np.ndarray:
    """The demo face: smooth curves of audio time, blendshapes in 0..1, angles in degrees."""
    return 0.5 + 0.3 * np.sin(2 * np.pi * 0.7 * t + channel * 0.3)


def _scene(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(SECONDS * RATE)) / RATE
    audio = rng.normal(0, 0.002, len(t))
    for start in np.arange(2.5, SECONDS - 1.2, 1.6):
        inside = (t >= start) & (t < start + 1.1)
        envelope = np.sin(np.pi * (t[inside] - start) / 1.1)
        f0 = 140 + 40 * rng.random()
        voice = sum(np.sin(2 * np.pi * f0 * k * t[inside] + rng.random()) / k for k in range(1, 8))
        audio[inside] += 0.2 * envelope * voice + 0.03 * envelope * rng.normal(0, 1, inside.sum())
    clap = int(CLAP_S * RATE)
    burst = int(0.03 * RATE)
    audio[clap:clap + burst] += rng.normal(0, 0.8, burst) * np.exp(-np.arange(burst) / (0.002 * RATE))
    return np.clip(audio, -0.99, 0.99).astype(np.float32)


def _device(audio: np.ndarray, offset: float, seed: int) -> np.ndarray:
    """What a device placed ``offset`` seconds "earlier" hears: shifted, quieter, its own noise."""
    rng = np.random.default_rng(seed)
    shift = int(round(abs(offset) * RATE))
    moved = np.concatenate([rng.normal(0, 0.002, shift), audio]) if offset > 0 else audio[shift:]
    return (0.6 * moved + rng.normal(0, 0.002, len(moved))).astype(np.float32)


def _video(wav: Path, target: Path, timecode: str | None = None) -> None:
    args = ["-y", "-f", "lavfi", "-i", "color=c=gray:s=64x64:r=10", "-i", str(wav), "-shortest",
            "-c:v", "mpeg4", "-q:v", "31", "-c:a", "pcm_s16le" if target.suffix == ".mov" else "aac"]
    if timecode:
        args += ["-timecode", timecode]
    done = media._run([*args, str(target)])
    if done.returncode != 0:
        raise media.MediaError(done.stderr.decode("utf-8", "replace")[-300:])


def _timecode(seconds: float, fps: int = 60) -> str:
    whole = int(seconds)
    frames = round((seconds - whole) * fps)
    return f"{whole // 3600:02d}:{whole % 3600 // 60:02d}:{whole % 60:02d}:{frames:02d}"


def _face_csv(path: Path, csv_offset: float, start_tc: float, drop: tuple[int, ...]) -> None:
    shapes = taxonomy.load("arkit52.v1")["blendshapes"]
    channels = taxonomy.face_channels()
    header = ["Timecode", "BlendshapeCount", *[n[0].upper() + n[1:] for n in shapes],
              "HeadYaw", "HeadPitch", "HeadRoll", "LeftEyeYaw", "LeftEyePitch", "LeftEyeRoll",
              "RightEyeYaw", "RightEyePitch", "RightEyeRoll"]
    rows = [",".join(header)]
    count = int((SECONDS + 1.0) * 60)
    for frame in range(count):
        if frame in drop:
            continue
        audio_time = frame / 60 - csv_offset
        values = [float(face_value(np.array([audio_time]), c)[0]) for c in range(len(channels))]
        shapes_part, angles = values[: len(shapes)], np.radians(values[len(shapes):])
        row_angles = [*angles[:3], angles[3], angles[4], 0.0, angles[5], angles[6], 0.0]
        stamp = _timecode(start_tc + frame / 60)
        rows.append(",".join([stamp, "61", *(f"{v:.6f}" for v in [*shapes_part, *row_angles])]))
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def build(dump: Path | str, root: Path | str) -> dict:
    """Write the demo dump and its data folder; returns both paths and the truth."""
    import soundfile as sf

    dump, root = Path(dump), Path(root)
    for folder in (dump, root):
        if folder.exists():
            shutil.rmtree(folder)
    sample.build(root)
    shutil.rmtree(root / "sessions")
    shutil.rmtree(root / "library")
    for name in ("mic", "iphone", "cam_a", "cam_b", "cam_c", "calibration"):
        (dump / name).mkdir(parents=True)
    tmp = dump / "_tmp"
    tmp.mkdir()
    for camera in ("cam_a", "cam_b", "cam_c"):
        sf.write(tmp / "cal.wav", np.zeros(RATE, dtype=np.float32), RATE)
        _video(tmp / "cal.wav", dump / "calibration" / f"{camera}.mp4")
    for number, truth in enumerate(TRUTH, start=1):
        audio = _scene(number)
        sf.write(dump / "mic" / f"MIC_{number:03d}.wav", audio, RATE, subtype="PCM_24")
        for camera in ("cam_a", "cam_b", "cam_c"):
            sf.write(tmp / f"{camera}.wav", _device(audio, truth[camera], number * 10 + len(camera)), RATE)
            _video(tmp / f"{camera}.wav", dump / camera / f"C{number:04d}.mp4")
        sf.write(tmp / "iphone.wav", _device(audio, truth["face_video"], number * 100), RATE)
        _video(tmp / "iphone.wav", dump / "iphone" / f"take_{number}.mov",
               timecode=_timecode(VIDEO_TIMECODE_S + 600 * number))
        csv_offset = truth["face_video"] - truth["csv_after_video"]
        _face_csv(dump / "iphone" / f"take_{number}.csv", csv_offset,
                  VIDEO_TIMECODE_S + 600 * number + truth["csv_after_video"], drop=(200, 201, 202))
    shutil.rmtree(tmp)
    # Realistic file clocks: take n was recorded about 10 minutes after take n-1.
    import os
    import time as clock

    now = clock.time()
    for number in range(1, len(TRUTH) + 1):
        stamp = now - 3600 + 600 * number
        for path in (dump / "mic" / f"MIC_{number:03d}.wav", dump / "iphone" / f"take_{number}.mov",
                     dump / "iphone" / f"take_{number}.csv",
                     *(dump / c / f"C{number:04d}.mp4" for c in ("cam_a", "cam_b", "cam_c"))):
            os.utime(path, (stamp, stamp))
    session = {
        "id": f"ses_20261215_{sample.SPEAKER.replace('_', '')}", "speaker": sample.SPEAKER, "date": "2026-12-15",
        "room": "Demo room",
        "devices": {"mic": {"model": "demo", "sample_rate": RATE, "bit_depth": 24},
                    "iphone": {"model": "demo", "app": "Live Link Face", "mode": "ARKit", "fps": 60},
                    "cameras": [{"id": c, "position": "front", "fps": 60, "resolution": "64x64"}
                                for c in ("cam_a", "cam_b", "cam_c")]},
        "calibration": {"board": "ChArUco 7x5", "files": [f"calibration/{c}.mp4" for c in ("cam_a", "cam_b", "cam_c")]},
    }
    (dump / ingest.SESSION).write_text(json.dumps(session, indent=2), encoding="utf-8")
    return {"dump": str(dump), "root": str(root), "truth": TRUTH}


def fill_sheet(dump: Path | str) -> None:
    """Do the operator's part of the sheet: the script and lines of each demo take."""
    import csv

    path = Path(dump) / ingest.SHEET
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["script"], row["lines"] = sample.SCRIPT, "l01-l03"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ingest.COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
