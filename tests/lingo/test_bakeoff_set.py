"""The listening-test line set and the native speaker's review spreadsheets."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from lingo.core import paths, schemas, taxonomy
from lingo.eval import review_sheets
from lingo.tts import hinglish
from services.text_normalization import normalize_text

ROOT = Path(__file__).resolve().parents[2]
DATA = review_sheets.load_set()
LINES = DATA["script"]["lines"]


@pytest.fixture
def lingo_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path / "lingo")
    return tmp_path / "lingo"


def _read(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.reader(handle))


def _texts_elsewhere() -> set[str]:
    texts = {p.read_text(encoding="utf-8").strip()
             for p in (ROOT / "docs/lingo/manual-tests/emotion-clips").glob("*.txt")}
    for source in (ROOT / "docs/lingo/recording-kit/script.json", ROOT / "lingo/train/eval_set.v1.json"):
        texts.update(line["text"].strip() for line in json.loads(source.read_text(encoding="utf-8"))["lines"])
    return texts


# ── The line set ─────────────────────────────────────────────────────────────

def test_script_is_a_valid_runner_script():
    assert schemas.validate("script", DATA["script"]) == []


def test_six_lines_per_emotion_one_of_each_kind():
    emotions = taxonomy.emotion_ids()
    assert Counter(line["emotion"] for line in LINES) == {e: 6 for e in emotions}
    for emotion in emotions:
        kinds = sorted(DATA["tags"][line["id"]][0] for line in LINES if line["emotion"] == emotion)
        assert kinds == sorted(DATA["tag_names"]), emotion
    assert set(DATA["tags"]) == {line["id"] for line in LINES}
    assert set(DATA["script"]["coverage_tags"]) == set(DATA["tag_names"])


def test_ids_seeds_and_texts_are_unique():
    assert [line["id"] for line in LINES] == [f"l{n:02d}" for n in range(1, 49)]
    assert len({line["seed"] for line in LINES}) == 48
    assert len({line["text"] for line in LINES}) == 48


def test_line_kinds_match_their_text():
    for line in LINES:
        kind, words = DATA["tags"][line["id"]][0], len(line["text"].split())
        if kind == "long":
            assert words >= 25, line["id"]
        if kind == "short":
            assert words <= 5, line["id"]
        if kind == "numbers":
            assert re.search(r"\d", line["text"]) and not re.search(r"\d", normalize_text(line["text"], "hi"))
        if kind != "short":
            assert hinglish.LATIN_WORD.search(line["text"]), line["id"]


def test_no_line_is_also_training_or_clip_text():
    """Test lines must be new to the voice: a trained voice may have heard the others."""
    assert not {line["text"].strip() for line in LINES} & _texts_elsewhere()


def test_engines_are_registered():
    from services import tts_backend

    assert set(DATA["engines"]) <= set(tts_backend._REGISTRY)


def test_every_english_word_has_a_listed_spelling():
    for line in LINES:
        for match in hinglish.LATIN_WORD.finditer(line["text"]):
            spelled = hinglish.spell(match.group(0), custom={})
            assert spelled["source"] in ("list", "letters"), (line["id"], match.group(0))


# ── Review spreadsheets ──────────────────────────────────────────────────────

def test_lines_sheet_shows_number_reading_only_where_it_changes():
    rows = review_sheets.line_rows(DATA, normalize_text)
    assert rows[0] == review_sheets.LINE_HEADER and len(rows) == 49
    by_id = {row[0]: row for row in rows[1:]}
    assert by_id["l03"][5] == normalize_text(by_id["l03"][4], "hi") != by_id["l03"][4]
    assert by_id["l01"][5] == ""
    assert by_id["l01"][2] == "medium" and by_id["l03"][3] == DATA["tag_names"]["numbers"]


def test_words_sheet_lists_each_word_once_with_its_lines(lingo_dir):
    lines = [{"id": "l01", "text": "Code और code, फिर CPU और zzyzx"}, {"id": "l02", "text": "code"}]
    rows = review_sheets.word_rows(lines)
    assert rows[0] == review_sheets.WORD_HEADER
    by_word = {row[0]: row for row in rows[1:]}
    assert set(by_word) == {"code", "CPU", "zzyzx"}
    assert by_word["code"][1:3] == [hinglish.bundled()[0]["code"], "l01 l02"]
    assert by_word["CPU"][5] == "Read letter by letter"
    assert by_word["zzyzx"][5].startswith("Not in the list")


def test_words_sheet_separates_the_letter_a_from_the_article(lingo_dir):
    rows = review_sheets.word_rows([{"id": "l01", "text": "A function, option A, a recipe"}])
    by_word = {row[0]: row for row in rows[1:]}
    assert by_word["a"][1:3] == [hinglish.bundled()[0]["a"], "l01"]
    assert by_word["A"][1] == hinglish.LETTER_NAMES["a"]


def test_words_sheet_marks_reviewed_custom_spellings_ok(lingo_dir):
    hinglish.save("code", "कोड", True)
    row = review_sheets.word_rows([{"id": "l01", "text": "code"}])[1]
    assert row[3] == "OK"


def test_all_words_adds_the_whole_list(lingo_dir):
    rows = review_sheets.word_rows([], all_words=True)
    assert len(rows) - 1 == len(hinglish.bundled()[0])


def test_export_writes_both_sheets_for_excel(lingo_dir, tmp_path):
    written = review_sheets.export(tmp_path / "out", normalize_text)
    assert [p.name for p in written] == ["lines.csv", "words.csv"]
    assert written[0].read_bytes().startswith(b"\xef\xbb\xbf")  # Excel needs the BOM for Devanagari
    assert len(_read(written[0])) == 49
    words = {row[0] for row in _read(written[1])[1:]}
    assert {"pizza", "function", "CPU", "a"} <= words and "A" not in words


def _sheet(tmp_path: Path, *rows: list[str]) -> Path:
    path = tmp_path / "words.csv"
    review_sheets.write_csv(path, [review_sheets.WORD_HEADER, *rows])
    return path


def test_apply_words_confirms_corrects_and_skips(tmp_path):
    saved = []
    path = _sheet(tmp_path,
                  ["code", "कोड", "l01", "OK", "", ""],
                  ["pizza", "पिज़्ज़ा", "l09", "", "पिज़ा", ""],
                  ["loop", "लूप", "l08", "", "", ""],
                  ["bug", "बग", "l14", "ok", "", ""])
    result = review_sheets.apply_words(path, save=lambda w, s, r: saved.append((w, s, r)) or {"word": w})
    assert saved == [("code", "कोड", True), ("pizza", "पिज़ा", True), ("bug", "बग", True)]
    assert result["problems"] == []


def test_apply_words_reports_bad_rows_and_keeps_the_rest(tmp_path, lingo_dir):
    path = _sheet(tmp_path, ["code", "कोड", "", "OK", "", ""], ["loop", "लूप", "", "", "loop", ""])
    result = review_sheets.apply_words(path)
    assert [item["word"] for item in result["saved"]] == ["code"]
    assert [(item["row"], item["word"]) for item in result["problems"]] == [(3, "loop")]
    assert hinglish.spell("code")["source"] == "custom"


def test_apply_words_refuses_another_sheet(tmp_path):
    path = tmp_path / "lines.csv"
    review_sheets.write_csv(path, review_sheets.line_rows(DATA, normalize_text))
    with pytest.raises(ValueError, match="not a words sheet"):
        review_sheets.apply_words(path)
