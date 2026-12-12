"""Comparing a transcript with the text it should say, for Hinglish.

Hinglish mixes scripts: a script may write "class" in Latin letters while
Whisper writes "क्लास", or the other way round. Comparing characters directly
would count every such word as wrong. Both sides are therefore reduced to a
consonant skeleton first: Devanagari is romanised, vowels are dropped (Hindi's
inherent vowel and English spelling never agree on them), aspiration and a few
spellings that sound alike are merged, and doubled letters collapse.

"programming" and "प्रोग्रामिंग" both become ``prgrmng``. A missing, repeated or
wrong word still changes the skeleton, which is what this check is for: it
catches skipped, garbled and runaway speech, not accent.
"""

from __future__ import annotations

import re
import unicodedata

_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "n",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "ळ": "l",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h",
}
#: Consonant + nukta (U+093C), and the precomposed forms.
_NUKTA = {"क": "k", "ख": "kh", "ग": "g", "ज": "z", "ड": "r", "ढ": "rh", "फ": "f", "य": "y"}
_PRECOMPOSED = {
    "क़": "k", "ख़": "kh", "ग़": "g", "ज़": "z",
    "ड़": "r", "ढ़": "rh", "फ़": "f", "य़": "y",
}
_VOWELS = {
    "अ": "a", "आ": "a", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u", "ऋ": "ri",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o", "ऍ": "e",
    "ा": "a", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o", "ॅ": "e",
}
_NASAL = {"ं": "n", "ँ": "n"}
_DIGITS = {chr(0x0966 + i): str(i) for i in range(10)}
_VIRAMA, _NUKTA_SIGN, _VISARGA = "्", "़", "ः"

# Applied in order to lower-case romanised text before vowels are dropped.
_SPELLINGS = (
    (re.compile(r"tion|sion|ssion"), "shn"),
    (re.compile(r"ck"), "k"),
    (re.compile(r"ph"), "f"),
    (re.compile(r"chh|ch"), "C"),
    (re.compile(r"sh"), "S"),
    (re.compile(r"x"), "ks"),
    (re.compile(r"qu"), "kv"),
    (re.compile(r"[cq]"), "k"),
    (re.compile(r"w"), "v"),
    (re.compile(r"z"), "j"),
    (re.compile(r"([bcdfgjklmnpqrstvC])h"), r"\1"),  # aspiration: kh -> k, th -> t
)
_DROP = re.compile(r"[aeiouy]")
_NOT_LETTER = re.compile(r"[^a-zA-Z]")


def romanise(text: str) -> str:
    """Devanagari to rough Latin letters; other characters pass through."""
    text = unicodedata.normalize("NFC", text)
    out: list[str] = []
    chars = list(text)
    i = 0
    while i < len(chars):
        ch = chars[i]
        nxt = chars[i + 1] if i + 1 < len(chars) else ""
        if ch in _CONSONANTS:
            if nxt == _NUKTA_SIGN:
                out.append(_NUKTA.get(ch, _CONSONANTS[ch]))
                i += 2
                continue
            out.append(_CONSONANTS[ch])
        elif ch in _PRECOMPOSED:
            out.append(_PRECOMPOSED[ch])
        elif ch in _VOWELS:
            out.append(_VOWELS[ch])
        elif ch in _NASAL:
            out.append(_NASAL[ch])
        elif ch == _VISARGA:
            out.append("h")
        elif ch in _DIGITS:
            out.append(_DIGITS[ch])
        elif ch in (_VIRAMA, _NUKTA_SIGN):
            pass
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def skeleton(text: str) -> str:
    """The consonant skeleton both sides are compared on (no spaces)."""
    words = []
    for word in romanise(text).lower().split():
        word = _NOT_LETTER.sub("", word)
        for pattern, repl in _SPELLINGS:
            word = pattern.sub(repl, word)
        word = _DROP.sub("", word)
        word = re.sub(r"(.)\1+", r"\1", word)
        words.append(word)
    return "".join(words)


def _distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def error_rate(reference: str, hypothesis: str) -> float:
    """Skeleton character error rate of ``hypothesis`` against ``reference``.

    0 is a perfect match; 1 means as many edits as the reference is long (it
    can exceed 1 when the take says much more than the text).
    """
    ref, hyp = skeleton(reference), skeleton(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return _distance(ref, hyp) / len(ref)
