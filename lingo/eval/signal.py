"""Signal measurements that need no model: numpy and scipy only.

* ``speech_bounds``: where speech starts and ends, from short-frame energy.
* ``loudness_lufs``: integrated loudness per ITU-R BS.1770-4 (K-weighting and
  the two gates), so recordings can be levelled without ffmpeg.
* ``pitch``: a YIN pitch track (de Cheveigné & Kawahara, 2002).
* ``prosody``: how much pitch and loudness move, which is what separates an
  excited line from a flat one. GRPO is rewarded for matching the teacher's
  own movement per emotion, because rewards on words and voice alone train
  expressive speech towards monotone (arXiv 2509.18531).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

RATE = 16_000


def load(path: Path | str, rate: int = RATE) -> np.ndarray:
    """Mono float32 audio at ``rate``."""
    import soundfile as sf

    audio, source_rate = sf.read(str(path), dtype="float32", always_2d=True)
    return resample(audio.mean(axis=1), source_rate, rate)


def resample(audio: np.ndarray, source_rate: int, rate: int) -> np.ndarray:
    if source_rate == rate:
        return np.ascontiguousarray(audio, dtype=np.float32)
    from scipy.signal import resample_poly

    divisor = math.gcd(int(source_rate), int(rate))
    return resample_poly(audio, rate // divisor, source_rate // divisor).astype(np.float32)


def _frames(audio: np.ndarray, size: int, hop: int) -> np.ndarray:
    if len(audio) < size:
        audio = np.pad(audio, (0, size - len(audio)))
    count = 1 + (len(audio) - size) // hop
    index = np.arange(size)[None, :] + hop * np.arange(count)[:, None]
    return audio[index]


def frame_db(audio: np.ndarray, rate: int = RATE, frame_s: float = 0.02, hop_s: float = 0.01) -> np.ndarray:
    frames = _frames(audio, int(rate * frame_s), int(rate * hop_s))
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-10))


def speech_bounds(audio: np.ndarray, rate: int = RATE, below_peak_db: float = 35.0,
                  floor_db: float = -55.0) -> tuple[float, float] | None:
    """(start, end) in seconds of the first and last frame that holds speech.

    A frame is speech when it is within ``below_peak_db`` of the loudest frame
    and above ``floor_db``. ``None`` when nothing qualifies.
    """
    hop_s = 0.01
    db = frame_db(audio, rate, hop_s=hop_s)
    if not len(db):
        return None
    threshold = max(float(db.max()) - below_peak_db, floor_db)
    active = np.flatnonzero(db >= threshold)
    if not len(active):
        return None
    return float(active[0] * hop_s), min(len(audio) / rate, float(active[-1] * hop_s + 0.02))


def clipped_fraction(audio: np.ndarray, level: float = 0.999) -> float:
    return float(np.count_nonzero(np.abs(audio) >= level)) / max(1, len(audio))


def _biquad(b, a):
    return np.asarray(b, dtype=np.float64), np.asarray(a, dtype=np.float64)


def _k_weighting(rate: int):
    """BS.1770 pre-filter (high shelf) and RLB high-pass, for any sample rate."""
    # High shelf: f0 1681.97 Hz, +4 dB, Q 0.7072 (pyloudnorm's derivation, MIT).
    f0, gain_db, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = math.tan(math.pi * f0 / rate)
    vh = 10 ** (gain_db / 20)
    vb = vh ** 0.4996667741545416
    a0 = 1 + k / q + k * k
    shelf = _biquad(
        [(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0],
        [1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0],
    )
    # High-pass: f0 38.14 Hz, Q 0.5003.
    f0, q = 38.13547087602444, 0.5003270373238773
    k = math.tan(math.pi * f0 / rate)
    a0 = 1 + k / q + k * k
    highpass = _biquad([1.0, -2.0, 1.0], [1.0, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0])
    return shelf, highpass


def loudness_lufs(audio: np.ndarray, rate: int) -> float:
    """Integrated loudness of mono ``audio`` (LUFS); ``-inf`` for silence."""
    from scipy.signal import lfilter

    if len(audio) < int(0.4 * rate):
        audio = np.pad(audio, (0, int(0.4 * rate) - len(audio)))
    (b1, a1), (b2, a2) = _k_weighting(rate)
    weighted = lfilter(b2, a2, lfilter(b1, a1, audio.astype(np.float64)))
    blocks = _frames(weighted, int(0.4 * rate), int(0.1 * rate))
    power = np.mean(blocks**2, axis=1)
    with np.errstate(divide="ignore"):
        block_lufs = -0.691 + 10 * np.log10(power)
    kept = power[block_lufs > -70.0]
    if not len(kept):
        return float("-inf")
    relative = -0.691 + 10 * np.log10(np.mean(kept)) - 10.0
    with np.errstate(divide="ignore"):
        kept = kept[(-0.691 + 10 * np.log10(kept)) > relative]
    if not len(kept):
        return float("-inf")
    return float(-0.691 + 10 * np.log10(np.mean(kept)))


def pitch(audio: np.ndarray, rate: int = RATE, fmin: float = 65.0, fmax: float = 500.0,
          threshold: float = 0.15) -> np.ndarray:
    """Pitch per 10 ms frame in Hz; 0 where the frame is unvoiced (YIN)."""
    hop = int(rate * 0.01)
    window = int(rate / fmin) + 1
    tau_min, tau_max = int(rate / fmax), window - 1
    frames = _frames(audio.astype(np.float64), 2 * window, hop)
    x = frames[:, :window]
    # Difference function d(tau) = sum (x_j - x_{j+tau})^2 via FFT cross terms.
    size = 1 << (3 * window - 1).bit_length()
    spec_full = np.fft.rfft(frames, size)
    spec_head = np.fft.rfft(x, size)
    cross = np.fft.irfft(spec_full * np.conj(spec_head), size)[:, :window]
    energy_head = np.sum(x**2, axis=1, keepdims=True)
    squares = np.cumsum(frames**2, axis=1)
    lags = np.arange(window)
    shifted = squares[:, lags + window - 1] - np.concatenate(
        [np.zeros((len(frames), 1)), squares[:, : window - 1]], axis=1)[:, lags]
    diff = energy_head + shifted - 2 * cross
    diff[:, 0] = 0
    cumulative = np.cumsum(diff[:, 1:], axis=1)
    cmnd = np.ones_like(diff)
    cmnd[:, 1:] = diff[:, 1:] * np.arange(1, window) / np.maximum(cumulative, 1e-12)
    f0 = np.zeros(len(frames))
    loud = frame_db(audio, rate, frame_s=2 * window / rate, hop_s=0.01)[: len(frames)]
    gate = max(float(loud.max()) - 30.0, -50.0) if len(loud) else 0.0
    for i in range(len(frames)):
        if i < len(loud) and loud[i] < gate:
            continue
        row = cmnd[i, tau_min:tau_max]
        below = np.flatnonzero(row < threshold)
        if not len(below):
            continue
        tau = below[0] + tau_min
        while tau + 1 < tau_max and cmnd[i, tau + 1] < cmnd[i, tau]:
            tau += 1
        if 0 < tau < window - 1:
            a, b, c = cmnd[i, tau - 1], cmnd[i, tau], cmnd[i, tau + 1]
            denom = a - 2 * b + c
            tau = tau + (0.5 * (a - c) / denom if abs(denom) > 1e-12 else 0.0)
        f0[i] = rate / tau
    return f0


PROSODY_FEATURES = ("f0_std_st", "f0_range_st", "energy_std_db")


def prosody(audio: np.ndarray, rate: int = RATE) -> dict:
    """Pitch movement (semitones) and loudness movement (dB) over voiced frames."""
    f0 = pitch(audio, rate)
    voiced = f0[f0 > 0]
    db = frame_db(audio, rate)[: len(f0)]
    if len(voiced) < 10:
        return {"voiced_ratio": round(len(voiced) / max(1, len(f0)), 3),
                "f0_median_hz": None, "f0_std_st": 0.0, "f0_range_st": 0.0, "energy_std_db": 0.0}
    semitones = 12 * np.log2(voiced / np.median(voiced))
    voiced_db = db[: len(f0)][f0[: len(db)] > 0]
    return {
        "voiced_ratio": round(len(voiced) / len(f0), 3),
        "f0_median_hz": round(float(np.median(voiced)), 1),
        "f0_std_st": round(float(np.std(semitones)), 3),
        "f0_range_st": round(float(np.percentile(semitones, 95) - np.percentile(semitones, 5)), 3),
        "energy_std_db": round(float(np.std(voiced_db)), 3) if len(voiced_db) else 0.0,
    }


def prosody_targets(measurements: dict[str, list[dict]]) -> dict[str, dict]:
    """Per emotion: mean and spread of each prosody feature over the recordings."""
    targets = {}
    for emotion, items in measurements.items():
        stats = {}
        for feature in PROSODY_FEATURES:
            values = np.array([m[feature] for m in items if m.get(feature) is not None], dtype=float)
            if len(values):
                stats[feature] = {"mean": round(float(values.mean()), 3),
                                  "std": round(float(values.std()), 3), "n": int(len(values))}
        if stats:
            targets[emotion] = stats
    return targets


#: Smallest spread a target may use, so one-off recordings don't make the match a knife edge.
_MIN_SPREAD = {"f0_std_st": 0.5, "f0_range_st": 1.5, "energy_std_db": 1.0}


def prosody_match(measured: dict, target: dict | None) -> float | None:
    """1 when a take moves like the teacher does in that emotion, towards 0 as it drifts."""
    if not target:
        return None
    scores = []
    for feature in PROSODY_FEATURES:
        stats = target.get(feature)
        if not stats or measured.get(feature) is None:
            continue
        spread = max(stats["std"], _MIN_SPREAD[feature])
        z = (measured[feature] - stats["mean"]) / spread
        scores.append(math.exp(-0.5 * z * z))
    return round(sum(scores) / len(scores), 4) if scores else None
