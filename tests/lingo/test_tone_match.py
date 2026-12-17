"""A passage's lines get one tone and one seed, so the voice doesn't change at the joins."""

from __future__ import annotations

import numpy as np

from lingo.tts import script, tone

RATE = 48000


def _voice(bass: float, seed: int, seconds: float = 2.0) -> np.ndarray:
    """Speech-like noise with a given low-band lift: same voice, different mic."""
    rng = np.random.default_rng(seed)
    n = int(seconds * RATE)
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, 1 / RATE)
    shape = 1 / (1 + (freqs / 3000) ** 2) * (1 + bass * (freqs < 250))
    y = np.fft.irfft(spectrum * shape, n=n)
    return (0.1 * y / np.sqrt((y ** 2).mean())).astype(np.float32)


def _bass_share(y: np.ndarray) -> float:
    power = np.abs(np.fft.rfft(y)) ** 2
    freqs = np.fft.rfftfreq(len(y), 1 / RATE)
    return float(power[freqs < 250].sum() / power.sum())


def test_lines_with_different_bass_are_brought_together():
    lines = [_voice(0.0, 1), _voice(0.0, 2), _voice(1.5, 3)]  # the third is boomy
    before = [_bass_share(y) for y in lines]
    matched, corrections = tone.match(lines, RATE)
    after = [_bass_share(y) for y in matched]
    assert max(after) - min(after) < 0.5 * (max(before) - min(before))
    # Only the odd one out is corrected much, and never beyond the cap.
    assert corrections[2] > 1.0 and max(corrections[:2]) < 1.0
    assert all(c <= tone.MAX_DB for c in corrections)
    # Loudness stays where mastering put it.
    for y, m in zip(lines, matched):
        assert abs(20 * np.log10(np.sqrt((m ** 2).mean()) / np.sqrt((y ** 2).mean()))) < 0.5


def test_a_single_line_or_matching_lines_are_left_alone():
    one = [_voice(0.0, 1)]
    assert tone.match(one, RATE)[0][0] is one[0]
    _, corrections = tone.match([_voice(0.0, 1), _voice(0.0, 2)], RATE)
    assert max(corrections) < 1.0


def test_a_big_difference_is_corrected_only_up_to_the_cap():
    _, corrections = tone.match([_voice(0.0, 1), _voice(0.0, 2), _voice(30.0, 3)], RATE)
    assert corrections[2] == tone.MAX_DB


def test_a_passage_shares_one_seed_and_a_line_seed_still_wins():
    lines = [{"id": f"l00{i}", "text": "एक।", "emotion": "neutral", "intensity": 2, "pause_after_ms": 350}
             for i in (1, 2, 3)]
    lines[2]["seed"] = 7
    parsed = script.parse({"id": "scr_0050", "kind": "lesson", "language": "hi-en", "lines": lines})
    assert parsed.passage
    shared = script.default_seed("scr_0050", script.PASSAGE_SEED)
    assert [line.seed for line in parsed.lines] == [shared, shared, 7]
    # Separate lines (not joined) keep a seed of their own each.
    for line in lines:
        line.pop("pause_after_ms")
    parsed = script.parse({"id": "scr_0050", "kind": "lesson", "language": "hi-en", "lines": lines})
    assert not parsed.passage
    assert parsed.lines[0].seed != parsed.lines[1].seed
