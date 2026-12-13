"""Face import (plan Track 4.5): Live Link Face CSV -> ``derived/face.json``.

The CSV (ARKit mode) has one row per captured frame: a timecode, the 52
blendshapes with capitalised names (``EyeBlinkLeft``), head yaw/pitch/roll and
yaw/pitch/roll for each eye. ``face.json`` (data-spec §6.8) has the 52 ARKit
names in Apple's order, head yaw/pitch/roll and eye yaw/pitch, in degrees,
at exactly 60 fps on the timeline of ``derived/audio.wav``.

Each output frame at audio time ``t`` reads the CSV at ``t + offset`` (the
sync offset of ``face_csv``), interpolating between the captured frames around
it; dropped frames are bridged the same way (the qc check counts them).
Before the CSV starts or after it ends, the nearest captured frame is held.

**Pilot check:** ``CSV_ANGLE_UNIT`` says how the CSV stores angles. If it is
wrong, angles come out far beyond 90° and the qc face check fails.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from lingo.core import taxonomy

FPS = 60
#: How the CSV stores head and eye angles: "radians" or "degrees" (confirm on the pilot).
CSV_ANGLE_UNIT = "radians"
#: face.json angle channel -> CSV column.
ANGLE_COLUMNS = {"headYaw": "HeadYaw", "headPitch": "HeadPitch", "headRoll": "HeadRoll",
                 "leftEyeYaw": "LeftEyeYaw", "leftEyePitch": "LeftEyePitch",
                 "rightEyeYaw": "RightEyeYaw", "rightEyePitch": "RightEyePitch"}


class FaceImportError(ValueError):
    pass


def _timecode(text: str, fps: int = FPS) -> float:
    hours, minutes, seconds, frames = text.strip().split(":")
    return int(hours) * 3600 + int(minutes) * 60 + int(seconds) + float(frames) / fps


def read_csv(path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Capture times (s from the first row), values in face.json channel order, and the channels."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    if len(rows) < 2 or not rows[0] or rows[0][0] != "Timecode":
        raise FaceImportError(f"{path.name} is not a Live Link Face CSV (no Timecode column).")
    header = rows[0]
    shapes = taxonomy.load("arkit52.v1")["blendshapes"]
    columns = {}
    for name in shapes:
        column = name[0].upper() + name[1:]
        if column not in header:
            raise FaceImportError(f"{path.name} has no {column} column: export it in ARKit mode.")
        columns[name] = header.index(column)
    for channel, column in ANGLE_COLUMNS.items():
        if column not in header:
            raise FaceImportError(f"{path.name} has no {column} column.")
        columns[channel] = header.index(column)
    channels = taxonomy.face_channels()
    times, values = [], []
    for number, row in enumerate(rows[1:], start=2):
        if not row or not row[0].strip():
            continue
        try:
            times.append(_timecode(row[0]))
            values.append([float(row[columns[c]]) for c in channels])
        except (ValueError, IndexError) as exc:
            raise FaceImportError(f"{path.name} row {number} can't be read: {exc}.") from exc
    if not times:
        raise FaceImportError(f"{path.name} has no frames.")
    stamps = np.asarray(times)
    order = np.argsort(stamps, kind="stable")
    data = np.asarray(values, dtype=np.float64)[order]
    stamps = stamps[order] - stamps[order][0]
    if CSV_ANGLE_UNIT == "radians":
        data[:, len(shapes):] = np.degrees(data[:, len(shapes):])
    return stamps, data, channels


def build(csv_path: Path, offset_s: float, duration_s: float, source: str) -> dict:
    """The face.json document for ``duration_s`` seconds of audio."""
    stamps, data, channels = read_csv(csv_path)
    count = int(round(duration_s * FPS))
    wanted = np.arange(count) / FPS + offset_s
    frames = np.empty((count, len(channels)))
    for index in range(len(channels)):
        frames[:, index] = np.interp(wanted, stamps, data[:, index])  # holds the ends outside the capture
    covered = int(np.count_nonzero((wanted >= stamps[0]) & (wanted <= stamps[-1])))
    shapes = len(taxonomy.load("arkit52.v1")["blendshapes"])
    frames[:, :shapes] = np.clip(frames[:, :shapes], 0.0, 1.0)
    return {
        "format": "lingo.face/1", "fps": FPS, "start": 0.0, "frame_count": count, "channels": channels,
        "units": {"blendshapes": "0..1", "angles": "degrees"},
        "source": source,
        "capture": {"offset_s": offset_s, "frames_captured": len(stamps),
                    "frames_outside_capture": count - covered, "angle_unit_in_csv": CSV_ANGLE_UNIT},
        "frames": np.round(frames, 5).tolist(),
    }
