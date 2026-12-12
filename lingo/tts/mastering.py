"""Studio mastering for generated takes (Track 1.4).

Every delivered take is 48 kHz / 24-bit PCM at −16 LUFS integrated with true
peaks at or below −1 dBTP. ffmpeg's ``loudnorm`` filter measures the take
(EBU R128 / ITU-R BS.1770). Gain is applied at 192 kHz in front of a peak
limiter, so peaks between samples are caught too, and the result is
resampled to 48 kHz. The limiter takes a little loudness off, so the gain is
corrected from the measured result and the render repeats (usually two
passes). ``loudnorm``'s own linear mode cannot raise quiet, peaky speech
without falling back to dynamic compression, which undershoots the target.

The measure-report parser is VoiceStudio's own
(``services.longform_render.parse_loudnorm_measure``).
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

TARGET_I = -16.0  # LUFS, integrated
TARGET_TP = -1.0  # dBTP ceiling
TARGET_LRA = 11.0
SAMPLE_RATE = 48_000
CODEC = "pcm_s24le"
#: Accepted distance from the loudness target.
TOLERANCE_LU = 0.5
#: Limiter ceiling, a little under TARGET_TP for the 48 kHz resample.
LIMIT_DB = -1.2
#: Gain-correction renders before giving up on the tolerance.
MAX_PASSES = 4
_TIMEOUT_S = 300


class MasteringFailed(RuntimeError):
    pass


@dataclass(frozen=True)
class LoudnessReport:
    input_i: float
    input_tp: float
    output_i: float
    output_tp: float
    output_lra: float
    target_i: float = TARGET_I
    target_tp: float = TARGET_TP
    sample_rate: int = SAMPLE_RATE
    bit_depth: int = 24
    gain_db: float = 0.0
    passes: int = 1

    @property
    def within_spec(self) -> bool:
        return abs(self.output_i - TARGET_I) <= TOLERANCE_LU and self.output_tp <= TARGET_TP + 0.05

    def as_dict(self) -> dict:
        return {**asdict(self), "within_spec": self.within_spec}


def _ffmpeg(ffmpeg: str, args: list[str]) -> str:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-nostdin", "-y", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=_TIMEOUT_S,
        creationflags=flags,
        check=False,
    )
    if result.returncode != 0:
        tail = (result.stderr or "").strip().splitlines()[-3:]
        raise MasteringFailed(f"ffmpeg exited with {result.returncode}: {' | '.join(tail)}")
    return result.stderr or ""


def _measure(ffmpeg: str, source: Path, ceiling: float):
    from services.longform_render import parse_loudnorm_measure

    stderr = _ffmpeg(ffmpeg, [
        "-i", str(source),
        "-af", f"loudnorm=I={TARGET_I}:TP={ceiling}:LRA={TARGET_LRA}:print_format=json",
        "-f", "null", "-",
    ])
    measured = parse_loudnorm_measure(stderr)
    if measured is None:
        raise MasteringFailed("could not measure loudness (silent or unreadable audio)")
    return measured


def _render(ffmpeg: str, source: Path, target: Path, gain_db: float) -> None:
    limit = 10 ** (LIMIT_DB / 20)
    chain = (
        f"aresample={SAMPLE_RATE * 4},volume={gain_db:.3f}dB,"
        f"alimiter=limit={limit:.5f}:attack=5:release=50:level=disabled,"
        f"aresample={SAMPLE_RATE}"
    )
    _ffmpeg(ffmpeg, [
        "-i", str(source), "-af", chain,
        "-ar", str(SAMPLE_RATE), "-c:a", CODEC, str(target),
    ])


def master(ffmpeg: str, source: Path, target: Path) -> LoudnessReport:
    """Write the mastered ``target`` from ``source`` and report its loudness."""
    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.stem + ".mastering.wav")
    first = _measure(ffmpeg, source, TARGET_TP)
    gain = TARGET_I - first.input_i
    report = None
    try:
        for attempt in range(1, MAX_PASSES + 1):
            _render(ffmpeg, source, tmp, gain)
            result = _measure(ffmpeg, tmp, TARGET_TP)
            report = LoudnessReport(
                input_i=first.input_i, input_tp=first.input_tp,
                output_i=result.input_i, output_tp=result.input_tp,
                output_lra=result.input_lra, gain_db=round(gain, 2), passes=attempt,
            )
            miss = TARGET_I - result.input_i
            if abs(miss) <= 0.1:
                break
            gain += miss
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()
    assert report is not None
    return report
