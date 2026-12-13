"""Lip sync from aligned letters (plan Track 2.5, the fallback until a trained face model).

The aligner (``lingo.data.align``) says when each Devanagari letter of a line
is spoken. Each letter is mapped to a mouth shape (viseme) as ARKit
blendshape weights: lips pressed for प ब म, lower lip under the teeth for फ़ and
व, wide for आ, spread for इ ए, rounded for उ ओ, and so on. A consonant without a
vowel sign carries Hindi's inherent अ, except at the end of a word, where Hindi
drops it. Shapes blend into their neighbours (coarticulation, a Gaussian over
time), the jaw follows the loudness of the audio, and lips really close on
प ब म however fast they go by.

English words are aligned through their Devanagari spelling, so they get the
same treatment. Every channel this writes is a mouth or jaw channel; eyes,
brows and head come from ``lingo.expression``.
"""

from __future__ import annotations

import unicodedata

import numpy as np

FPS = 60
#: Gaussian width of coarticulation (seconds): how far a shape reaches into its neighbours.
BLEND_S = 0.035
#: Weight of the resting mouth, so silence (no letters near) closes the mouth.
REST_WEIGHT = 0.15

POSES: dict[str, dict[str, float]] = {
    "closed": {"jawOpen": 0.04, "mouthClose": 0.04, "mouthPressLeft": 0.45, "mouthPressRight": 0.45,
               "mouthRollLower": 0.15, "mouthRollUpper": 0.1},
    "labiodental": {"jawOpen": 0.08, "mouthRollLower": 0.45, "mouthUpperUpLeft": 0.2, "mouthUpperUpRight": 0.2},
    "open": {"jawOpen": 0.5, "mouthLowerDownLeft": 0.25, "mouthLowerDownRight": 0.25},
    "mid": {"jawOpen": 0.3, "mouthLowerDownLeft": 0.12, "mouthLowerDownRight": 0.12},
    "spread": {"jawOpen": 0.18, "mouthStretchLeft": 0.3, "mouthStretchRight": 0.3,
               "mouthSmileLeft": 0.12, "mouthSmileRight": 0.12},
    "spread_open": {"jawOpen": 0.3, "mouthStretchLeft": 0.25, "mouthStretchRight": 0.25},
    "round": {"jawOpen": 0.14, "mouthPucker": 0.6, "mouthFunnel": 0.3},
    "round_open": {"jawOpen": 0.3, "mouthFunnel": 0.5, "mouthPucker": 0.3},
    "teeth": {"jawOpen": 0.12, "mouthLowerDownLeft": 0.08, "mouthLowerDownRight": 0.08},
    "palatal": {"jawOpen": 0.1, "mouthFunnel": 0.25, "mouthPucker": 0.15},
    "velar": {"jawOpen": 0.18},
}

_CONSONANT = {
    **dict.fromkeys("पफबभम", "closed"),
    **dict.fromkeys("व", "labiodental"),
    **dict.fromkeys("तथदधनसलरटठडढणळ", "teeth"),
    **dict.fromkeys("चछजझशषयञ", "palatal"),
    **dict.fromkeys("कखगघहङ", "velar"),
}
#: A nukta changes some consonants' place: फ़ is f, ज़ is z.
_NUKTA_CHANGES = {"फ": "labiodental", "ज": "teeth"}
_VOWEL = {
    "अ": "mid", "आ": "open", "ा": "open", "इ": "spread", "ि": "spread", "ई": "spread", "ी": "spread",
    "ए": "spread", "े": "spread", "ऐ": "spread_open", "ै": "spread_open", "ऋ": "spread", "ृ": "spread",
    "उ": "round", "ु": "round", "ऊ": "round", "ू": "round",
    "ओ": "round_open", "ो": "round_open", "औ": "round_open", "ौ": "round_open", "ऑ": "round_open",
    "ॉ": "round_open", "ॅ": "spread_open",
}
NUKTA, HALANT = "़", "्"
_NASAL = {"ं", "ँ"}


def keyframes(chars) -> list[tuple[float, float, float, str]]:
    """(start, end, peak, viseme) for every sound, in order; ``chars`` from Aligner.align_detailed."""
    letters = [unicodedata.normalize("NFD", c.char) for c in chars]
    out: list[tuple[float, float, float, str]] = []
    for index, char in enumerate(chars):
        letter = letters[index]
        nxt = letters[index + 1] if index + 1 < len(chars) else ""
        same_word_next = index + 1 < len(chars) and chars[index + 1].word == char.word
        start, end = char.start, max(char.end, char.start + 0.02)
        if letter in _CONSONANT:
            viseme = _CONSONANT[letter]
            if nxt == NUKTA and letter in _NUKTA_CHANGES:
                viseme = _NUKTA_CHANGES[letter]
            follow = letters[index + 2] if nxt == NUKTA and index + 2 < len(chars) else nxt
            follows_in_word = same_word_next and (nxt != NUKTA or (index + 2 < len(chars)
                                                                  and chars[index + 2].word == char.word))
            has_vowel = follow in _VOWEL or follow == HALANT
            if follows_in_word and not has_vowel:
                # The inherent अ: the consonant, then the vowel before the next letter.
                gap_end = chars[index + 1].start if index + 1 < len(chars) else end
                middle = start + 0.4 * (max(gap_end, end) - start)
                out.append((start, middle, start + 0.15 * (middle - start), viseme))
                out.append((middle, max(gap_end, end), (middle + max(gap_end, end)) / 2, "mid"))
            else:
                out.append((start, end, start + 0.3 * (end - start), viseme))
        elif letter in _VOWEL:
            out.append((start, end, (start + end) / 2, _VOWEL[letter]))
        elif letter in _NASAL and out:
            previous = out[-1]
            out.append((start, end, (start + end) / 2, previous[3]))
        # Nukta, halant and visarga add no shape of their own.
    return out


def mouth(chars, duration: float, loudness: np.ndarray | None = None, loudness_fps: int = 100) -> dict[str, np.ndarray]:
    """Mouth and jaw channels at ``FPS`` for ``duration`` seconds."""
    frames = int(round(duration * FPS))
    times = np.arange(frames) / FPS
    keys = keyframes(chars)
    channels = sorted({name for pose in POSES.values() for name in pose})
    values = {name: np.zeros(frames) for name in channels}
    if not keys or not frames:
        return values
    peaks = np.array([k[2] for k in keys])
    weights = np.exp(-0.5 * ((times[:, None] - peaks[None, :]) / BLEND_S) ** 2)  # frames × keys
    total = weights.sum(axis=1) + REST_WEIGHT
    for name in channels:
        target = np.array([POSES[k[3]].get(name, 0.0) for k in keys])
        values[name] = (weights @ target) / total
    if loudness is not None and len(loudness):
        level = np.interp(times, np.arange(len(loudness)) / loudness_fps, loudness)
        speech = level[level >= np.percentile(level, 30)]  # the louder part of the line (all of it if steady)
        reference = np.percentile(speech, 95) if speech.size and np.any(speech > 0) else 1.0
        gain = np.clip(0.35 + 0.9 * level / max(reference, 1e-9), 0.3, 1.2)
        for name in ("jawOpen", "mouthLowerDownLeft", "mouthLowerDownRight"):
            values[name] = values[name] * gain
    # Lips meet on प ब म, however briefly.
    for start, end, _, viseme in keys:
        if viseme != "closed":
            continue
        inside = (times >= start) & (times <= end)
        if not inside.any():
            inside = np.abs(times - (start + end) / 2) == np.abs(times - (start + end) / 2).min()
        values["jawOpen"][inside] = np.minimum(values["jawOpen"][inside], 0.06)
        values["mouthClose"][inside] = values["jawOpen"][inside] * 0.9
        for name in ("mouthPressLeft", "mouthPressRight"):
            values[name][inside] = np.maximum(values[name][inside], 0.4)
    return {name: np.clip(v, 0.0, 1.0) for name, v in values.items()}
