"""Stray pauses: silences in a take that the text doesn't call for.

A take spoken in one go places its pauses from the punctuation, but the
engine also samples a few of its own: in about one take in four, VoiceStudio
TTS stops for 150–400 ms in the middle of a phrase ("प्रोग्रामिंग लैंग्वेज में |
इंस्ट्रक्शन का"). A listener hears that as a hesitation.

Each silence is placed in the text by how much of the speech comes before it,
measured in syllables (``style.syllables``, which counts Devanagari and Latin
words on one scale). A silence near a punctuation mark or paragraph break is
the text's own pause and stays as it is. A silence far from every one is
stray: it shrinks to the short gap between two words. Measured on 21 takes,
pauses at punctuation fell within 0.13 s of where the text puts them, and
stray ones 1.2 s or more from any punctuation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from lingo.tts import style

#: Shorter silences are the ordinary gaps between words, left alone.
STRAY_MIN_S = 0.15
#: What a stray pause shrinks to: a gap between words, not a stop.
KEEP_S = 0.06
#: How far a silence may sit from a punctuation mark and still be its pause:
#: a base allowance plus a share of the speech, since the estimate drifts
#: through a long take.
NEAR_S = 0.45
NEAR_SHARE = 0.03
#: Crossfade at each cut, so it never clicks.
FADE_S = 0.005

#: Marks where a person may pause, and paragraph breaks.
_BREAK = re.compile(r"[,;:।॥.?!…\-–—]|\n\s*\n")


@dataclass(frozen=True)
class Stray:
    start_s: float
    length_s: float


def break_shares(text: str) -> list[float]:
    """Where each pause mark falls, as the share of the text's syllables before it."""
    total = style.syllables(text)
    if not total:
        return []
    shares = [style.syllables(text[: m.start()]) / total for m in _BREAK.finditer(text)]
    return [s for s in shares if 0 < s < 1]  # one at the very start or end isn't inside the take


def strays(audio, rate: int, text: str) -> list[Stray]:
    """The silences in ``audio`` that no pause mark in ``text`` accounts for."""
    import numpy as np

    mask = style.speech_mask(audio, rate, bridge_s=0.0)
    on = np.flatnonzero(mask)
    if on.size < 2:
        return []
    frame = style._FRAME_S
    spoken = np.cumsum(mask) * frame  # speech up to and including each frame
    first = spoken[on[0]] - frame
    total = spoken[on[-1]] - first
    if total <= 0:
        return []
    marks = [share * total for share in break_shares(text)]
    near = NEAR_S + NEAR_SHARE * total
    found = []
    for a, b in zip(on[:-1], on[1:]):
        length = (b - a - 1) * frame
        if length < STRAY_MIN_S:
            continue
        at = spoken[a] - first
        if all(abs(at - mark) > near for mark in marks):
            found.append(Stray(start_s=(a + 1) * frame, length_s=length))
    return found


def shorten(audio, rate: int, found: list[Stray]):
    """``audio`` with each stray pause cut down to ``KEEP_S``, from its middle."""
    import numpy as np

    audio = np.asarray(audio)
    if not found:
        return audio
    fade = max(1, int(FADE_S * rate))
    pieces = []
    cursor = 0
    for stray in sorted(found, key=lambda s: s.start_s):
        start = int(stray.start_s * rate)
        length = int(stray.length_s * rate)
        cut = length - int(KEEP_S * rate)
        if cut <= 2 * fade:
            continue
        cut_from = start + (length - cut) // 2
        pieces.append(audio[cursor:cut_from + fade])
        cursor = cut_from + cut - fade
        # Overlap the two edges so the join is smooth.
        ramp = np.linspace(1.0, 0.0, fade, dtype=np.float32)
        if audio.ndim > 1:
            ramp = ramp[:, None]
        tail = pieces[-1][-fade:] * ramp + audio[cursor:cursor + fade] * (1 - ramp)
        pieces[-1] = np.concatenate([pieces[-1][:-fade], tail.astype(audio.dtype)])
        cursor += fade
    pieces.append(audio[cursor:])
    return np.concatenate(pieces)


def tidy(audio, rate: int, text: str):
    """``(audio, strays)``: the take with its stray pauses shortened, and what was found."""
    found = strays(audio, rate, text)
    return shorten(audio, rate, found), found
