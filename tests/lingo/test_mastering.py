"""Track 1.4: mastering to −16 LUFS / −1 dBTP at 48 kHz 24-bit, with real ffmpeg."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from lingo.tts import mastering
from services.ffmpeg_utils import find_ffmpeg

FFMPEG = find_ffmpeg()
pytestmark = pytest.mark.skipif(not FFMPEG, reason="ffmpeg not available")


def _speechlike(path, sr: int, level: float, spike: bool) -> None:
    """Syllable-rate bursts of harmonic tone, optionally with one hard peak."""
    rng = np.random.default_rng(7)
    t = np.arange(int(sr * 4.0)) / sr
    voice = sum(np.sin(2 * np.pi * f * t) / (i + 1) for i, f in enumerate((140, 280, 420, 900)))
    envelope = (np.sin(2 * np.pi * 4.0 * t) > 0).astype(float) * (0.6 + 0.4 * rng.random(t.size))
    audio = voice * envelope
    audio = level * audio / np.max(np.abs(audio))
    if spike:
        audio[sr] = 0.99
    sf.write(path, audio, sr, subtype="PCM_16")


@pytest.mark.parametrize(
    ("sr", "level", "spike"),
    [(24_000, 0.05, False), (24_000, 0.05, True), (44_100, 0.9, False), (48_000, 0.3, True)],
)
def test_takes_land_on_target_whatever_comes_in(tmp_path, sr, level, spike):
    source, target = tmp_path / "raw.wav", tmp_path / "out" / "audio.wav"
    _speechlike(source, sr, level, spike)
    report = mastering.master(FFMPEG, source, target)
    assert report.within_spec, report.as_dict()
    assert abs(report.output_i - mastering.TARGET_I) <= 0.2
    assert report.output_tp <= mastering.TARGET_TP
    info = sf.info(target)
    assert (info.samplerate, info.subtype) == (48_000, "PCM_24")
    assert abs(info.duration - 4.0) < 0.05
    assert not list(target.parent.glob("*.mastering.wav"))


def test_silence_is_refused(tmp_path):
    source = tmp_path / "silent.wav"
    sf.write(source, np.zeros(48_000), 48_000)
    with pytest.raises(mastering.MasteringFailed):
        mastering.master(FFMPEG, source, tmp_path / "out.wav")
