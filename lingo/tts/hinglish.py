"""English words of a Hinglish line, in Devanagari, for engines that read only Indian scripts.

IndicF5 was trained on Indian-script text: "fractions" in Latin letters came
out as "फर्चांच", while फ्रैक्शन्स was read correctly. Before such an engine
gets a line, every Latin-script word is replaced by its Devanagari spelling:

1. a spelling the team corrected or confirmed in the app (``lingo.db``);
2. else the bundled word list (``hinglish_words.v1.json``), written the way
   Indian teachers say the words;
3. else letter names for abbreviations and single letters (OTP → ओटीपी);
4. else spelling rules, which only approximate English.

Each replacement is reported with its source and whether a person reviewed
it, so an unreviewed word is visible before the audio ships (``meta.json``
and the script check) and can be fixed once for good.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from lingo.core import db

WORD_LIST = Path(__file__).resolve().with_name("hinglish_words.v1.json")

#: Engines that get Devanagari instead of Latin-script English words.
ENGINES = frozenset({"indicf5"})

LATIN_WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")
_DEVANAGARI = re.compile(r"^[ऀ-ॿ‌‍]+$")
_WORD_KEY = re.compile(r"^[a-z]+(?:'[a-z]+)*$")
MAX_WORD = 40

LETTER_NAMES = {
    "a": "ए", "b": "बी", "c": "सी", "d": "डी", "e": "ई", "f": "एफ", "g": "जी",
    "h": "एच", "i": "आई", "j": "जे", "k": "के", "l": "एल", "m": "एम", "n": "एन",
    "o": "ओ", "p": "पी", "q": "क्यू", "r": "आर", "s": "एस", "t": "टी", "u": "यू",
    "v": "वी", "w": "डब्ल्यू", "x": "एक्स", "y": "वाई", "z": "ज़ेड",
}


class InvalidWord(ValueError):
    """A word or spelling the list cannot hold."""


def key(word: str) -> str:
    return word.lower().replace("’", "'")


@lru_cache(maxsize=1)
def bundled() -> tuple[dict[str, str], frozenset[str]]:
    data = json.loads(WORD_LIST.read_text(encoding="utf-8"))
    return dict(data["words"]), frozenset(data.get("reviewed", ()))


def _custom() -> dict[str, tuple[str, bool]]:
    with db.connect() as conn:
        rows = conn.execute("SELECT word, spelling, reviewed FROM hinglish_words").fetchall()
    return {row["word"]: (row["spelling"], bool(row["reviewed"])) for row in rows}


def check(word: str, spelling: str | None = None) -> str:
    """The list key of ``word``; raises InvalidWord for anything else."""
    k = key(word.strip())
    if not k or len(k) > MAX_WORD or not _WORD_KEY.match(k):
        raise InvalidWord("A word is English letters only (an apostrophe is allowed).")
    if spelling is not None and (not spelling or len(spelling) > 4 * MAX_WORD
                                 or not _DEVANAGARI.match(spelling)):
        raise InvalidWord("A spelling is Devanagari only, with no spaces.")
    return k


def save(word: str, spelling: str, reviewed: bool = True) -> dict:
    """Store a corrected or confirmed spelling (takes precedence over the list)."""
    k = check(word, spelling)
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO hinglish_words (word, spelling, reviewed, updated_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(word) DO UPDATE SET spelling = excluded.spelling, "
            "reviewed = excluded.reviewed, updated_at = excluded.updated_at",
            (k, spelling, int(reviewed), db.now()),
        )
    return {"word": k, "spelling": spelling, "reviewed": reviewed, "source": "custom"}


def remove(word: str) -> bool:
    """Drop a stored spelling; the bundled list (or the rules) apply again."""
    k = check(word)
    with db.connect() as conn:
        return conn.execute("DELETE FROM hinglish_words WHERE word = ?", (k,)).rowcount > 0


def listing() -> list[dict]:
    words, reviewed = bundled()
    custom = _custom()
    out = {k: {"word": k, "spelling": v, "reviewed": k in reviewed, "source": "list"}
           for k, v in words.items()}
    for k, (spelling, ok) in custom.items():
        out[k] = {"word": k, "spelling": spelling, "reviewed": ok, "source": "custom"}
    return sorted(out.values(), key=lambda item: item["word"])


def spell(word: str, custom: dict[str, tuple[str, bool]] | None = None, *,
          before_english: bool = False) -> dict:
    """How one Latin-script word is written for the engine, and where that came from.

    ``before_english`` says the next word is English too. A capital "A" then
    starts an English phrase ("A function is ...") and is the article, not the
    letter of "option A".
    """
    if word == "A" and before_english:
        word = "a"
    k = key(word)
    custom = _custom() if custom is None else custom
    if k in custom:
        spelling, ok = custom[k]
        return {"word": word, "spelling": spelling, "source": "custom", "reviewed": ok}
    letters = word.replace("'", "").replace("’", "")
    words, reviewed = bundled()
    # Abbreviations (OTP) and capital letters (S, Z) are read letter by letter,
    # as are lone lowercase letters (x, y), except the list's article "a" and
    # pronoun "i".
    if (len(letters) > 1 and letters.isupper()) or (len(letters) == 1 and (
            letters.isupper() or k not in words)):
        return {"word": word, "spelling": "".join(LETTER_NAMES[c] for c in letters.lower()),
                "source": "letters", "reviewed": True}
    if k in words:
        return {"word": word, "spelling": words[k], "source": "list", "reviewed": k in reviewed}
    return {"word": word, "spelling": by_rules(k), "source": "rules", "reviewed": False}


def convert(text: str) -> tuple[str, list[dict]]:
    """``text`` with every Latin-script word in Devanagari, and what was replaced."""
    if not LATIN_WORD.search(text):
        return text, []
    custom = _custom()
    found: list[dict] = []

    def one(match: re.Match) -> str:
        entry = spell_at(match, custom)
        found.append(entry)
        return entry["spelling"]

    return LATIN_WORD.sub(one, text), found


_NEXT_IS_ENGLISH = re.compile(r"\s+[A-Za-z]")


def spell_at(match: re.Match, custom: dict[str, tuple[str, bool]] | None = None) -> dict:
    """:func:`spell` for one match of :data:`LATIN_WORD`, using the word after it."""
    return spell(match.group(0), custom,
                 before_english=bool(_NEXT_IS_ENGLISH.match(match.string, match.end())))


def unreviewed(text: str) -> list[dict]:
    """The words of ``text`` whose spelling no person has confirmed yet."""
    return [entry for entry in convert(text)[1] if not entry["reviewed"]]


# ── Spelling rules: the fallback for words not in the list ───────────────────
#
# English spelling to Devanagari in one left-to-right pass. Consonant units
# join with a virama; vowel units take their matra after a consonant and their
# full form elsewhere. Only an approximation: every word spelled here is
# reported as unreviewed.

_V = "V"
_C = "C"
_N = "N"  # anusvara before a consonant (bank → बैंक)

# (independent form, matra)
_VOWELS = {
    "a": ("अ", ""), "aa": ("आ", "ा"), "i": ("इ", "ि"), "ii": ("ई", "ी"),
    "u": ("उ", "ु"), "uu": ("ऊ", "ू"), "e": ("ए", "े"), "ai": ("ऐ", "ै"),
    "o": ("ओ", "ो"), "au": ("ऑ", "ॉ"), "aai": ("आइ", "ाइ"), "aau": ("आउ", "ाउ"),
    "yuu": ("यू", "्यू"), "oi": ("ऑइ", "ॉइ"),
}

_CONSONANTS = {
    "b": "ब", "c": "क", "d": "ड", "f": "फ", "g": "ग", "h": "ह", "j": "ज", "k": "क",
    "l": "ल", "m": "म", "n": "न", "p": "प", "q": "क", "r": "र", "s": "स", "t": "ट",
    "v": "व", "w": "व", "y": "य", "z": "ज़",
}

# Longest first. Each maps to a sequence of (kind, value).
_GRAPHEMES: list[tuple[str, list[tuple[str, str]]]] = [
    ("stion", [(_C, "श"), (_C, "च"), (_V, "a"), (_C, "न")]),
    ("tion", [(_C, "श"), (_V, "a"), (_C, "न")]),
    ("sion", [(_C, "ज़"), (_V, "a"), (_C, "न")]),
    ("ture", [(_C, "च"), (_V, "a"), (_C, "र")]),
    ("igh", [(_V, "aai")]),
    ("tch", [(_C, "च")]),
    ("dge", [(_C, "ज")]),
    ("sch", [(_C, "स"), (_C, "क")]),
    ("ph", [(_C, "फ")]), ("sh", [(_C, "श")]), ("ch", [(_C, "च")]),
    ("th", [(_C, "थ")]), ("wh", [(_C, "व")]), ("ck", [(_C, "क")]),
    ("qu", [(_C, "क"), (_C, "व")]), ("x", [(_C, "क"), (_C, "स")]),
    ("ng", [(_N, ""), (_C, "ग")]), ("nk", [(_N, ""), (_C, "क")]),
    ("ee", [(_V, "ii")]), ("ea", [(_V, "ii")]), ("oo", [(_V, "uu")]),
    ("ou", [(_V, "aau")]), ("ow", [(_V, "aau")]), ("ai", [(_V, "e")]),
    ("ay", [(_V, "e")]), ("oa", [(_V, "o")]), ("oi", [(_V, "oi")]),
    ("oy", [(_V, "oi")]), ("au", [(_V, "au")]), ("aw", [(_V, "au")]),
    ("ie", [(_V, "ii")]), ("ue", [(_V, "uu")]), ("ew", [(_V, "yuu")]),
    ("ey", [(_V, "ii")]),
    ("er", [(_V, "a"), (_C, "र")]), ("ir", [(_V, "a"), (_C, "र")]),
    ("ur", [(_V, "a"), (_C, "र")]), ("ar", [(_V, "aa"), (_C, "र")]),
    ("or", [(_V, "au"), (_C, "र")]),
]

_SOFT = set("eiy")
_BROAD_A = {"ss", "st", "sk", "sp", "th", "nc", "ft"}
_LETTER_VOWELS = set("aeiou")


def _open_syllable(word: str, i: int) -> bool:
    """Whether the vowel at ``i`` is followed by one consonant and a vowel
    (or a final silent e): "code", "paper", "time"."""
    j = i + 1
    if j >= len(word) or word[j] in _LETTER_VOWELS:
        return False
    k = j + 1
    return k < len(word) and word[k] in _LETTER_VOWELS


def _units(word: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    i = 0
    n = len(word)
    while i < n:
        ch = word[i]
        if i + 1 < n and word[i + 1] == ch and ch not in _LETTER_VOWELS:
            i += 1  # doubled consonant: say it once (class → क्लास)
            continue
        for pattern, seq in _GRAPHEMES:
            if word.startswith(pattern, i):
                out.extend(seq)
                i += len(pattern)
                break
        else:
            if ch == "e" and i == n - 1 and out and out[-1][0] == _C and n > 2:
                i += 1  # silent final e (code, time)
                continue
            if ch in _LETTER_VOWELS:
                out.append((_V, _vowel(word, i, ch)))
            elif ch == "y" and i == n - 1 and i > 0:
                out.append((_V, "ii"))  # happy
            elif ch == "y" and i > 0 and word[i - 1] not in _LETTER_VOWELS:
                out.append((_V, _vowel(word, i, "i")))  # python, system
            elif ch == "y" and word.startswith("ey", i - 1) and i == n - 1:
                out.append((_V, "ii"))
            elif ch == "c":
                out.append((_C, "स" if i + 1 < n and word[i + 1] in _SOFT else "क"))
            elif ch in _CONSONANTS:
                out.append((_C, _CONSONANTS[ch]))
            i += 1
    return out


def _vowel(word: str, i: int, ch: str) -> str:
    open_ = _open_syllable(word, i)
    if ch == "a":
        if i == len(word) - 1:
            return "aa"
        # Indian English keeps the long a of class, fast, ask, path, dance.
        if word[i + 1:i + 3] in _BROAD_A:
            return "aa"
        return "e" if open_ else "ai"
    if ch == "e":
        return "ii" if open_ and i == 0 else "e"
    if ch == "i":
        return "aai" if open_ else "i"
    if ch == "o":
        return "o" if open_ or i == len(word) - 1 else "au"
    return "yuu" if open_ else "a"  # u


def by_rules(word: str) -> str:
    units = _units(word.lower().replace("'", "").replace("’", ""))
    text = ""
    prev = None
    for kind, value in units:
        if kind == _V:
            full, matra = _VOWELS[value]
            text += matra if prev == _C else full
        elif kind == _N:
            text += "ं"
            kind = _V  # the anusvara closes the syllable: no virama before it
        else:
            if prev == _C:
                text += "्"
            text += value
        prev = kind
    return text
