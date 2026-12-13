"""Reading recordings with the app's ffmpeg: audio as samples, start timecode, length."""

from __future__ import annotations

import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

#: Sample rate every sync measurement is made at.
SYNC_RATE = 16_000
_TIMEOUT_S = 600
#: ffmpeg prints a timecode's frame field without padding ("10:31:04:0").
_TIMECODE = re.compile(r"timecode\s*:\s*(\d{1,2}):(\d{2}):(\d{2})[:;.](\d{1,3})")
_DURATION = re.compile(r"Duration:\s*(\d+):(\d{2}):(\d{2}(?:\.\d+)?)")


class MediaError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def ffmpeg() -> str:
    from services.ffmpeg_utils import find_ffmpeg

    found = find_ffmpeg()
    if not found:
        raise MediaError("ffmpeg is not installed. Install it from Settings → Audio tools.")
    return found


def _run(args: list[str]) -> subprocess.CompletedProcess:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    return subprocess.run([ffmpeg(), "-hide_banner", "-nostdin", *args], capture_output=True,
                          timeout=_TIMEOUT_S, creationflags=flags, check=False)


def audio(path: Path, rate: int = SYNC_RATE) -> np.ndarray:
    """Mono float32 audio of any recording (WAV, MOV, MP4) at ``rate``."""
    done = _run(["-i", str(path), "-vn", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"])
    if done.returncode != 0:
        tail = done.stderr.decode("utf-8", "replace").strip().splitlines()[-2:]
        raise MediaError(f"{path.name}: no audio could be read ({' | '.join(tail)}).")
    samples = np.frombuffer(done.stdout, dtype=np.float32)
    if not samples.size:
        raise MediaError(f"{path.name} has no audio track.")
    return samples


def info(path: Path) -> dict:
    """Duration (seconds) and start timecode (seconds into the day, or None) of a recording."""
    done = _run(["-i", str(path)])
    text = done.stderr.decode("utf-8", "replace")
    duration = None
    match = _DURATION.search(text)
    if match:
        hours, minutes, seconds = match.groups()
        duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    timecode = None
    match = _TIMECODE.search(text)
    if match:
        hours, minutes, seconds, frames = (int(v) for v in match.groups())
        fps = _frame_rate(text) or 60.0
        timecode = hours * 3600 + minutes * 60 + seconds + frames / fps
    return {"duration_s": duration, "timecode_s": timecode}


def _frame_rate(text: str) -> float | None:
    match = re.search(r"(\d+(?:\.\d+)?) fps", text)
    return float(match.group(1)) if match else None
