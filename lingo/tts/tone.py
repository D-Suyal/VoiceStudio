"""Matching the tone of a passage's lines before they are joined.

Each line of a passage is a separate generation, so its bass and brightness
drift a little from line to line, and the joins are heard as small changes of
voice. Before joining (``lingo.tts.assemble``) every line's long-term spectrum
(its average over the speech, in third-octave bands) is measured; the
passage's tone is the median of the lines' spectra, and each line gets a
gentle, smooth EQ towards it, never more than ``MAX_DB`` in any band. The
line's loudness stays where mastering put it.

The EQ only evens out tone. It can't remove a change of voice, which is why a
passage is generated from one voice clip (``lingo.tts.runner``).
"""

from __future__ import annotations

import numpy as np

#: Largest correction in any band, in dB: enough to even out drift, too
#: little to change the voice.
MAX_DB = 3.0
#: Third-octave band centres measured and corrected (Hz).
BANDS = tuple(round(100 * 2 ** (i / 3)) for i in range(-1, 21))  # 79 Hz .. 10 kHz
_N_FFT = 2048
#: Frames counted as speech: the loudest half of the line.
_SPEECH_SHARE = 0.5


def _speech_frames(y: np.ndarray) -> np.ndarray:
    hop = _N_FFT // 4
    if len(y) < _N_FFT:
        y = np.pad(y, (0, _N_FFT - len(y)))
    starts = np.arange(0, len(y) - _N_FFT + 1, hop)
    frames = np.stack([y[s: s + _N_FFT] for s in starts]) * np.hanning(_N_FFT)
    energy = (frames ** 2).sum(axis=1)
    keep = energy >= np.quantile(energy, 1 - _SPEECH_SHARE)
    return frames[keep]


def spectrum_db(y: np.ndarray, sr: int) -> np.ndarray:
    """The line's average speech level in each band of ``BANDS`` (dB)."""
    power = (np.abs(np.fft.rfft(_speech_frames(y), axis=1)) ** 2).mean(axis=0)
    freqs = np.fft.rfftfreq(_N_FFT, 1 / sr)
    levels = []
    for centre in BANDS:
        band = (freqs >= centre / 2 ** (1 / 6)) & (freqs < centre * 2 ** (1 / 6))
        levels.append(power[band].mean() if band.any() else 0.0)
    return 10 * np.log10(np.maximum(levels, 1e-12))


def corrections(spectra: list[np.ndarray]) -> list[np.ndarray]:
    """Per line, the smooth gain (dB per band) that moves it to the passage's tone."""
    if len(spectra) < 2:
        return [np.zeros(len(BANDS)) for _ in spectra]
    # The overall level is mastering's job: compare shapes, not loudness.
    shapes = [s - s.mean() for s in spectra]
    target = np.median(np.stack(shapes), axis=0)
    kernel = np.array([0.25, 0.5, 0.25])
    out = []
    for shape in shapes:
        gain = np.convolve(np.pad(target - shape, 1, mode="edge"), kernel, mode="valid")
        out.append(np.clip(gain - gain.mean(), -MAX_DB, MAX_DB))
    return out


def apply(y: np.ndarray, sr: int, gain_db: np.ndarray) -> np.ndarray:
    """``y`` with the band gains applied (zero phase), at its original speech level."""
    if not np.any(gain_db):
        return y
    freqs = np.fft.rfftfreq(len(y), 1 / sr)
    curve_db = np.interp(np.log2(np.maximum(freqs, 1.0)), np.log2(BANDS), gain_db)
    shaped = np.fft.irfft(np.fft.rfft(y) * 10 ** (curve_db / 20), n=len(y))
    before = np.sqrt((_speech_frames(y) ** 2).mean())
    after = np.sqrt((_speech_frames(shaped) ** 2).mean())
    return (shaped * (before / after if after > 0 else 1.0)).astype(y.dtype)


def match(lines: list[np.ndarray], sr: int) -> tuple[list[np.ndarray], list[float]]:
    """The lines with their tone matched, and each line's largest correction (dB)."""
    gains = corrections([spectrum_db(y, sr) for y in lines])
    return ([apply(y, sr, g) for y, g in zip(lines, gains)],
            [round(float(np.abs(g).max()), 2) for g in gains])
