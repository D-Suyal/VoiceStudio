"""Track 4.10: what recording scripts cover, and suggesting lines for the gaps."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest

from lingo.core import taxonomy
from lingo.data import coverage_script as cs
from lingo.data.__main__ import main
from lingo.tts import hinglish
from lingo.tts import script as script_mod
from lingo.validate.crosscheck import check_gesture_cue
from services.text_normalization import normalize_text

ROOT = Path(__file__).resolve().parents[2]


def _script(*lines):
    return {"id": "scr_0001", "kind": "coverage", "language": "hi-en",
            "lines": [{"id": f"l{n:02d}", **line} for n, line in enumerate(lines, start=1)]}


# ── Counting ─────────────────────────────────────────────────────────────────

def test_sound_units_include_nukta_conjuncts_and_marks():
    found = cs.sounds("क़लम ज्ञान दुःख गाँव")
    assert found["क़"] == 1 and found["क"] == 0  # क़ is its own sound
    assert found["conjunct"] == 1 and found["ञ"] == 1  # ज्ञ = ज + ् + ञ
    assert found["ः"] == 1 and found["ँ"] == 1
    assert found["आ"] == 2  # the vowel sign ा (ज्ञान, गाँव) counts as the vowel आ


def test_number_patterns():
    assert sorted(cs.numbers_in("कीमत ₹12.50 है")) == ["money"]
    assert sorted(cs.numbers_in("कुल 2,50,000 रुपये")) == ["lakh_crore", "money"]
    assert sorted(cs.numbers_in("4:30 बजे, 15/08/2026 को, 95% अंक")) == ["date", "percent", "time"]
    assert sorted(cs.numbers_in("7 बच्चे, 42 सवाल, 1500 लोग")) == ["single_digit", "thousands", "two_digit"]
    assert cs.numbers_in("वह 2रा आया, π लगभग 3.14 है") == ["ordinal", "decimal"]


def test_english_mix_and_line_shapes():
    assert cs._mix("आज हम पढ़ेंगे।") == "hindi_only"
    assert cs._mix("आज हम loops पढ़ेंगे।") == "few_english"
    assert cs._mix("function, loop और variable पढ़ेंगे") == "many_english"
    assert cs._mix("Let's start now, पढ़ते हैं") == "english_clause"
    assert cs._shapes("समझ आया?") == ["question", "short"]


def test_features_of_a_line():
    found = cs.features({"text": "ये 3 बातें याद रखो!", "emotion": "explaining", "intensity": 3,
                         "gesture_cue": "counting:3"}, normalize_text)
    for name in ("emotion:explaining", "intensity:explaining:3", "gesture:counting", "counting:3",
                 "number:single_digit", "mix:hindi_only", "shape:exclamation", "sound:त"):
        assert found[name] >= 1, name


# ── Analysis ─────────────────────────────────────────────────────────────────

def test_the_voice_kit_has_no_gestures_or_digits():
    kit = json.loads((ROOT / "docs/lingo/recording-kit/script.json").read_text(encoding="utf-8"))
    result = cs.analyze([kit], normalize_text)
    assert result["lines"] == 480
    assert {"gesture:counting", "number:money", "pointing:board"} <= set(result["gaps"])
    assert not any(gap.startswith("emotion:") for gap in result["gaps"])


def test_unread_numbers_and_unspelled_english_are_listed():
    result = cs.analyze([_script({"text": "3/4 हिस्सा zzyzx, Rs 99", "emotion": "neutral", "intensity": 2})],
                        normalize_text)
    assert result["unread_numbers"] == ["scr_0001/l01"]
    assert result["english_without_spelling"] == ["zzyzx"]  # "Rs" is read in Hindi


# ── Suggesting ───────────────────────────────────────────────────────────────

def test_templates_are_valid_lines_with_reviewed_english():
    lines = cs.template_lines()
    gestures = taxonomy.load("gestures.v1")
    known, _ = hinglish.bundled()
    assert len(lines) > 150 and len({line["text"] for line in lines}) == len(lines)
    for line in lines:
        assert line["emotion"] in taxonomy.emotion_ids() and line["intensity"] in (1, 2, 3)
        assert not check_gesture_cue(line["gesture_cue"], gestures) if line.get("gesture_cue") else True
        assert not re.search(r"\d", normalize_text(line["text"], "hi")), line["text"]
        for match in hinglish.LATIN_WORD.finditer(normalize_text(line["text"], "hi")):
            assert hinglish.key(match.group(0)) in known or match.group(0).isupper(), match.group(0)


def test_a_pilot_script_from_nothing_closes_every_gap():
    lines, left = cs.suggest([], cs.template_lines(), normalize_text)
    assert left == {} and 50 < len(lines) <= 120
    document = cs.script_document("scr_0100", lines, "Pilot coverage")
    assert script_mod.problems(document) == []
    assert cs.analyze([document], normalize_text)["complete"]
    again, _ = cs.suggest([], cs.template_lines(), normalize_text)
    assert again == lines  # the same every time


def test_existing_scripts_are_counted_and_not_repeated():
    first, _ = cs.suggest([], cs.template_lines(), normalize_text)
    existing = cs.script_document("scr_0100", first[:40], "first part")
    rest, left = cs.suggest([existing], cs.template_lines(), normalize_text)
    assert left == {} and not {line["text"] for line in rest} & {line["text"] for line in first[:40]}
    assert len(rest) < len(first)


def test_the_teams_own_lines_win_a_tie(tmp_path):
    pool = tmp_path / "lines.csv"
    with pool.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "emotion", "intensity", "gesture_cue"])
        writer.writeheader()
        writer.writerow({"text": "ये 5 चीज़ें गिनो, फिर आगे बढ़ेंगे।", "emotion": "explaining", "intensity": "2",
                         "gesture_cue": "counting:5"})
    own = cs.read_pool(pool)
    have = cs.template_lines()
    have = [line for line in have if line.get("gesture_cue") != "counting:5"]
    lines, _ = cs.suggest([], own + have, normalize_text)
    assert own[0] in lines


def test_review_sheet_shows_how_lines_are_read(tmp_path):
    document = cs.script_document("scr_0100", [{"text": "अगर एक pen ₹12.50 का है?", "emotion": "questioning",
                                                "intensity": 2}], "t")
    path = tmp_path / "review.csv"
    cs.write_review(path, document, normalize_text)
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == cs.REVIEW_HEADER
    assert rows[1][5] == "अगर एक पेन बारह रुपये पचास पैसे का है?"


# ── Command line ─────────────────────────────────────────────────────────────

def test_command_line(tmp_path, capsys):
    assert main(["coverage-script", "--suggest", "--id", "scr_0100", "--out", str(tmp_path)]) == 0
    made = tmp_path / "scr_0100.json"
    assert made.is_file() and (tmp_path / "scr_0100-review.csv").is_file()
    assert main(["coverage-script", str(made)]) == 0
    out = capsys.readouterr().out
    assert "0 gaps" in out
    assert main(["coverage-script", "--suggest", "--out", str(tmp_path)]) == 1


@pytest.mark.parametrize("phase", ["pilot", "full"])
def test_every_target_feature_is_reachable_in_principle(phase):
    """Each target names a feature some line can have (no typo'd targets)."""
    wanted = cs.wanted(phase)
    gestures = taxonomy.load("gestures.v1")
    assert all(f"pointing:{t}" in wanted for t in gestures["pointing_targets"])
    assert all(name.split(":", 1)[0] in {"emotion", "intensity", "gesture", "counting", "pointing", "emblem",
                                         "number", "mix", "shape", "sound"} for name in wanted)
