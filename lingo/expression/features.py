"""Speech features (plan Track 3.2): loudness, pitch and stressed words of a line.

Everything at 100 frames a second on 16 kHz mono audio, with numpy and scipy
only. Pitch is a normalised autocorrelation (70–400 Hz, voiced when the peak
is clear): enough to find which words stand out, not a pitch tracker for
singing. A word is stressed when its loudness and pitch together are well
above the line's average; at most one stressed word per ``MIN_STRESS_GAP_S``,
so nods and brow raises don't turn into a nervous tic.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

RATE = 16_000
FPS = 100
HOP = RATE // FPS
MIN_STRESS_GAP_S = 1.2
STRESS_Z = 0.5


@dataclass
class Features:
    duration: float
    loudness: np.ndarray          # linear RMS per frame
    pitch: np.ndarray             # Hz per frame, 0 where unvoiced
    words: list = field(default_factory=list)   # lingo.data.align.Word
    chars: list = field(default_factory=list)   # lingo.data.align.Char
    stressed: list[int] = field(default_factory=list)  # word indices
    question: bool = False


def loudness(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float64)
    frames = len(audio) // HOP
    if not frames:
        return np.zeros(0)
    return np.sqrt(np.mean(audio[: frames * HOP].reshape(frames, HOP) ** 2, axis=1))


def pitch(audio: np.ndarray, low: float = 70.0, high: float = 400.0) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float64)
    window = 2 * int(RATE / low)
    frames = len(audio) // HOP
    out = np.zeros(frames)
    lo_lag, hi_lag = int(RATE / high), int(RATE / low)
    for index in range(frames):
        segment = audio[index * HOP: index * HOP + window]
        if len(segment) < window or not np.any(segment):
            continue
        segment = segment - segment.mean()
        spectrum = np.fft.rfft(segment, 2 * window)
        auto = np.fft.irfft(spectrum * np.conj(spectrum))[:window]
        if auto[0] <= 0:
            continue
        auto = auto / auto[0]
        lag = lo_lag + int(np.argmax(auto[lo_lag:hi_lag]))
        if auto[lag] > 0.5:
            out[index] = RATE / lag
    return out


def _z(values: np.ndarray) -> np.ndarray:
    spread = values.std()
    return (values - values.mean()) / spread if spread > 0 else np.zeros_like(values)


def stressed_words(words, level: np.ndarray, f0: np.ndarray) -> list[int]:
    """Indices of the stressed words (see the module docstring)."""
    if len(words) < 2 or not len(level):
        return []
    db = 20 * np.log10(level + 1e-9)
    scores = []
    for word in words:
        a, b = int(word.start * FPS), max(int(word.start * FPS) + 1, int(word.end * FPS))
        voiced = f0[a:b][f0[a:b] > 0]
        scores.append((float(db[a:b].max()) if b <= len(db) and a < len(db) else -120.0,
                       float(np.median(voiced)) if voiced.size else 0.0))
    energy = _z(np.array([s[0] for s in scores]))
    tone = np.array([s[1] for s in scores])
    tone_z = _z(tone) if np.count_nonzero(tone) > 1 else np.zeros_like(tone)
    combined = energy + 0.5 * tone_z
    chosen: list[int] = []
    for index in np.argsort(-combined):
        if combined[index] < STRESS_Z:
            break
        if all(abs(words[index].start - words[j].start) >= MIN_STRESS_GAP_S for j in chosen):
            chosen.append(int(index))
    return sorted(chosen)


def extract(audio: np.ndarray, words, chars, text: str) -> Features:
    level, f0 = loudness(audio), pitch(audio)
    return Features(duration=len(audio) / RATE, loudness=level, pitch=f0, words=list(words), chars=list(chars),
                    stressed=stressed_words(words, level, f0), question=text.strip().endswith("?"))
