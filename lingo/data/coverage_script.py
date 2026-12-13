"""Coverage scripts (plan Track 4.10): what do our scripts cover, and what to add?

``analyze`` counts what a set of scripts asks the teacher to say:

* emotions, and each emotion at each strength;
* gesture cues: each gesture type, counting 1–10, each pointing target, each emblem;
* number patterns the Hindi reader supports (small and two-digit numbers,
  thousands, lakh/crore, decimals, money, percentages, times, dates, ordinals);
* sounds: every Hindi sound unit (consonants with nukta forms, vowels and vowel
  signs, nasals, visarga, conjuncts) in the text *as read aloud*, numbers as
  words and English words in their Devanagari spelling, which is how the
  engines and the aligner hear them;
* how English is mixed in (none, a few words, many, a whole clause) and the
  shape of lines (questions, exclamations, long, short).

``suggest`` fills the gaps against ``coverage_script_targets.v1.json``: from a
pool of candidate lines (the templates in ``coverage_templates.v1.json``, plus
any lines the team writes), it keeps picking the line that fills the most
remaining gaps, and writes a new coverage script with a review sheet. A native
speaker reviews every suggested line before it is recorded.
"""

from __future__ import annotations

import csv
import itertools
import json
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path

from lingo.core import taxonomy
from lingo.tts import hinglish

HERE = Path(__file__).parent
TARGETS = HERE / "coverage_script_targets.v1.json"
TEMPLATES = HERE / "coverage_templates.v1.json"
VARIANTS = 4
STRENGTH = {1: "slightly", 2: "normal", 3: "strongly"}

NUMBER_PATTERNS = {
    "money": re.compile(r"(₹\s?\d|\bRs\.?\s?\d|\d\s?रुपये)"),
    "percent": re.compile(r"\d\s?%"),
    "time": re.compile(r"\b\d{1,2}:\d{2}\b"),
    "date": re.compile(r"\b\d{1,2}/\d{1,2}/\d{4}\b"),
    "ordinal": re.compile(r"\d+(?:ला|ली|ले|रा|री|रे|था|थी|थे|वाँ|वीं|वें)"),
    "lakh_crore": re.compile(r"\b\d{1,2},\d{2},\d{3}\b|\d+\s?(?:लाख|करोड़)"),
    "decimal": re.compile(r"(?<![₹\d.])\b\d+\.\d+\b"),
    "thousands": re.compile(r"\b\d{3,5}\b"),
    "two_digit": re.compile(r"\b[1-9]\d\b"),
    "single_digit": re.compile(r"\b\d\b"),
}
_LATIN_WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")
_DIGITS = re.compile(r"\d")
_CONSONANTS = set("कखगघङचछजझञटठडढणतथदधनपफबभमयरलळवशषसह")
_VOWELS = {"अ": "अ", "आ": "आ", "इ": "इ", "ई": "ई", "उ": "उ", "ऊ": "ऊ", "ऋ": "ऋ", "ए": "ए", "ऐ": "ऐ",
           "ओ": "ओ", "औ": "औ", "ऑ": "ऑ", "ा": "आ", "ि": "इ", "ी": "ई", "ु": "उ", "ू": "ऊ", "ृ": "ऋ",
           "े": "ए", "ै": "ऐ", "ो": "ओ", "ौ": "औ", "ॉ": "ऑ"}
_MARKS = {"ं", "ँ", "ः"}
NUKTA, HALANT = "़", "्"


@lru_cache(maxsize=1)
def targets() -> dict:
    return json.loads(TARGETS.read_text(encoding="utf-8"))


def sound_inventory() -> list[str]:
    """Every sound unit counted, minus the ones Hinglish teaching never needs."""
    ignored = set(targets()["ignored_sounds"])
    units = sorted(_CONSONANTS) + [c + NUKTA for c in "कखगजडढफ"] + sorted(set(_VOWELS.values())) + sorted(_MARKS)
    return [u for u in units if unicodedata.normalize("NFC", u) not in ignored and u not in ignored] + ["conjunct"]


def sounds(spoken_devanagari: str) -> Counter:
    """Sound units of Devanagari text (NFD, so a nukta letter is consonant + nukta)."""
    text = unicodedata.normalize("NFD", spoken_devanagari)
    found: Counter = Counter()
    for index, char in enumerate(text):
        if char in _CONSONANTS:
            unit = char + NUKTA if index + 1 < len(text) and text[index + 1] == NUKTA else char
            found[unit] += 1
            after = index + 2 if unit.endswith(NUKTA) else index + 1
            if after + 1 < len(text) and text[after] == HALANT and text[after + 1] in _CONSONANTS:
                found["conjunct"] += 1
        elif char in _VOWELS:
            found[_VOWELS[char]] += 1
        elif char in _MARKS:
            found[char] += 1
    return found


def read_aloud(text: str, normalize, custom: dict | None = None) -> str:
    """The line as the engines read it: numbers as Hindi words, English words in Devanagari."""
    spoken = normalize(text, "hi")
    if custom is None:
        return hinglish.LATIN_WORD.sub(lambda m: hinglish.spell_at(m, {})["spelling"], spoken)
    return hinglish.LATIN_WORD.sub(lambda m: hinglish.spell_at(m, custom)["spelling"], spoken)


def _mix(text: str) -> str:
    words = text.split()
    latin = [bool(_LATIN_WORD.fullmatch(re.sub(r"[^\w'’]", "", w) or "-")) for w in words]
    if not any(latin):
        return "hindi_only"
    longest = max(len(list(group)) for flag, group in itertools.groupby(latin) if flag)
    if longest >= 3:
        return "english_clause"
    return "many_english" if sum(latin) >= 3 else "few_english"


def _shapes(text: str) -> list[str]:
    stripped, count = text.strip(), len(text.split())
    found = []
    if stripped.endswith("?"):
        found.append("question")
    if stripped.endswith("!"):
        found.append("exclamation")
    if count >= 20:
        found.append("long")
    if count <= 5:
        found.append("short")
    return found


#: Patterns that mean something beyond the number (a sum of money can also be
#: in lakh); each is counted on its own. The plain sizes only count digits no
#: special pattern explains.
_SPECIAL = ("money", "percent", "time", "date", "ordinal", "lakh_crore", "decimal")


def numbers_in(text: str) -> list[str]:
    """The number patterns of ``text``."""
    found, taken = [], []
    for name in _SPECIAL:
        for match in NUMBER_PATTERNS[name].finditer(text):
            found.append(name)
            taken.append(match.span())
    # Digits of a special pattern (the 50 of ₹12.50, the 30 of 4:30) aren't plain numbers.
    for match in re.finditer(r"\d[\d,.:/]*", text):
        if any(a < match.end() and match.start() < b for a, b in taken):
            continue
        for name in ("thousands", "two_digit", "single_digit"):
            if NUMBER_PATTERNS[name].fullmatch(match.group(0)):
                found.append(name)
                break
    return found


def features(line: dict, normalize, custom: dict | None = None) -> Counter:
    """What one script line contributes: feature name -> count."""
    text = line["text"]
    out: Counter = Counter()
    emotion, intensity = line["emotion"], line.get("intensity", 2)
    out[f"emotion:{emotion}"] += 1
    out[f"intensity:{emotion}:{intensity}"] += 1
    cue = line.get("gesture_cue")
    if cue:
        kind, _, value = cue.partition(":")
        out[f"gesture:{kind}"] += 1
        if kind == "counting" and value.isdigit():
            out[f"counting:{int(value)}"] += 1
        elif kind == "pointing" and value:
            out[f"pointing:{value}"] += 1
        elif kind == "emblem" and value:
            out[f"emblem:{value}"] += 1
    for pattern in set(numbers_in(text)):
        out[f"number:{pattern}"] += 1
    out[f"mix:{_mix(text)}"] += 1
    for shape in _shapes(text):
        out[f"shape:{shape}"] += 1
    for unit, count in sounds(read_aloud(text, normalize, custom)).items():
        out[f"sound:{unicodedata.normalize('NFC', unit) if unit != 'conjunct' else unit}"] += count
    return out


def wanted(phase: str = "pilot") -> dict[str, int]:
    """Feature -> how many the phase's script set needs."""
    goal, config = targets()["phases"][phase], targets()
    out: dict[str, int] = {}
    for emotion in taxonomy.emotion_ids():
        out[f"emotion:{emotion}"] = goal["lines_per_emotion"]
        for intensity in (1, 2, 3):
            out[f"intensity:{emotion}:{intensity}"] = goal["lines_per_emotion_intensity"]
    for kind in config["gesture_types"]:
        out[f"gesture:{kind}"] = goal["cues_per_gesture_type"]
    for value in goal["counting_values"]:
        out[f"counting:{value}"] = 1
    gestures = taxonomy.load("gestures.v1")
    for target in gestures["pointing_targets"]:
        out[f"pointing:{target}"] = goal["lines_per_pointing_target"]
    for sign in gestures["emblem_signs"]:
        out[f"emblem:{sign}"] = goal["lines_per_emblem"]
    for pattern in NUMBER_PATTERNS:
        out[f"number:{pattern}"] = goal["lines_per_number_pattern"]
    for mix in ("hindi_only", "few_english", "many_english", "english_clause"):
        out[f"mix:{mix}"] = goal["lines_per_mix"]
    for shape in ("question", "exclamation", "long", "short"):
        out[f"shape:{shape}"] = goal["lines_per_shape"]
    rare = {unicodedata.normalize("NFC", u) for u in config["rare_sounds"]}
    for unit in sound_inventory():
        name = unicodedata.normalize("NFC", unit) if unit != "conjunct" else unit
        out[f"sound:{name}"] = goal["rare_sound_occurrences"] if name in rare else goal["sound_occurrences"]
    return out


def _lines(scripts: list[dict]) -> list[dict]:
    return [line for script in scripts for line in script["lines"]]


def analyze(scripts: list[dict], normalize, phase: str = "pilot", custom: dict | None = None) -> dict:
    """Coverage of ``scripts`` against ``phase``, with the gaps and lines worth a look."""
    have: Counter = Counter()
    unread, unreviewed = [], set()
    for script in scripts:
        for line in script["lines"]:
            have.update(features(line, normalize, custom))
            if _DIGITS.search(normalize(line["text"], "hi")):
                unread.append(f"{script['id']}/{line['id']}")
            for match in hinglish.LATIN_WORD.finditer(normalize(line["text"], "hi")):  # "Rs 99" is read in Hindi
                if hinglish.spell_at(match, custom or {})["source"] == "rules":
                    unreviewed.add(hinglish.key(match.group(0)))
    need = wanted(phase)
    gaps = {feature: need[feature] - have.get(feature, 0) for feature in need if have.get(feature, 0) < need[feature]}
    return {"phase": phase, "lines": len(_lines(scripts)), "have": dict(have), "wanted": need, "gaps": gaps,
            "complete": not gaps, "unread_numbers": unread, "english_without_spelling": sorted(unreviewed)}


# ── Suggesting lines ─────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _templates() -> dict:
    return json.loads(TEMPLATES.read_text(encoding="utf-8"))


def template_lines() -> list[dict]:
    """Every template, filled in up to ``VARIANTS`` ways (slots cycle so variants differ)."""
    doc = _templates()
    slots = dict(doc["slots"])
    known, _ = hinglish.bundled()
    slots["topic"] = [t for t in slots["topic"] if t in known]  # only English words with a reviewed spelling
    out = []
    for number, template in enumerate(doc["templates"]):
        names = sorted(set(re.findall(r"\{(\w+?)2?\}", template["text"] + template.get("gesture_cue", ""))))
        variants = 1 if not names else VARIANTS
        cue_slots = re.findall(r"\{(\w+?)\}", template.get("gesture_cue", ""))
        if cue_slots:  # a cue that varies (counting:{n_small}) tries every value of its slot
            variants = len(slots[cue_slots[0]])
        seen = set()
        for variant in range(variants):
            values = {}
            for name in names:
                pool = slots[name]
                values[name] = pool[(variant + number) % len(pool)]
                values[f"{name}2"] = pool[(variant + number + 1) % len(pool)]
            text = template["text"].format(**values)
            if text in seen:
                continue
            seen.add(text)
            # A template may list strengths: its variants take them in turn.
            strengths = template["intensity"] if isinstance(template["intensity"], list) else [template["intensity"]]
            line = {"text": text, "emotion": template["emotion"], "intensity": strengths[variant % len(strengths)]}
            if template.get("gesture_cue"):
                line["gesture_cue"] = template["gesture_cue"].format(**values)
            out.append(line)
    return out


def read_pool(path: Path) -> list[dict]:
    """The team's own candidate lines: a JSON list or a CSV with text, emotion, intensity, gesture_cue."""
    if path.suffix.lower() == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
        rows = rows.get("lines", rows) if isinstance(rows, dict) else rows
    else:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    out = []
    for row in rows:
        if not (row.get("text") or "").strip() or not row.get("emotion"):
            continue
        line = {"text": row["text"].strip(), "emotion": row["emotion"].strip(),
                "intensity": int(row.get("intensity") or 2)}
        if (row.get("gesture_cue") or "").strip():
            line["gesture_cue"] = row["gesture_cue"].strip()
        out.append(line)
    return out


#: Lines count for whole features; sound occurrences count a fifth, so sounds
#: steer the choice between otherwise equal lines without dominating it.
WEIGHTS = {"sound": 0.2}


def suggest(scripts: list[dict], pool: list[dict], normalize, *, phase: str = "pilot", limit: int = 200,
            custom: dict | None = None) -> tuple[list[dict], dict]:
    """Pick lines from ``pool`` until the gaps close or ``limit`` lines; returns them and the gaps left."""
    gaps = dict(analyze(scripts, normalize, phase, custom)["gaps"])
    existing = {line["text"] for line in _lines(scripts)}
    candidates = [(line, features(line, normalize, custom)) for line in pool if line["text"] not in existing]
    chosen = []
    while gaps and candidates and len(chosen) < limit:
        def gain(item):
            return sum(min(gaps.get(name, 0), count) * WEIGHTS.get(name.split(":", 1)[0], 1.0)
                       for name, count in item[1].items())
        best = max(range(len(candidates)), key=lambda i: gain(candidates[i]))
        if gain(candidates[best]) <= 0:
            break
        line, found = candidates.pop(best)
        chosen.append(line)
        for name, count in found.items():
            if name in gaps:
                gaps[name] -= count
                if gaps[name] <= 0:
                    del gaps[name]
    return chosen, gaps


def script_document(script_id: str, lines: list[dict], title: str) -> dict:
    width = max(2, len(str(len(lines))))
    return {"id": script_id, "kind": "coverage", "title": title, "language": "hi-en", "numbers": "hi",
            "lines": [{"id": f"l{n:0{width}d}", **line} for n, line in enumerate(lines, start=1)]}


REVIEW_HEADER = ["ID", "Emotion", "Strength", "Gesture", "Line", "How it is read", "Natural? (write OK)",
                 "Better version (if not OK)", "Notes"]


def write_review(path: Path, document: dict, normalize, custom: dict | None = None) -> None:
    """The native speaker's sheet (Excel, UTF-8 with BOM): one row per suggested line."""
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(REVIEW_HEADER)
        for line in document["lines"]:
            writer.writerow([line["id"], line["emotion"], STRENGTH.get(line["intensity"], line["intensity"]),
                             line.get("gesture_cue", ""), line["text"], read_aloud(line["text"], normalize, custom),
                             "", "", ""])
