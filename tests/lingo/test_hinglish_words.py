"""English words in Devanagari for engines that read only Indian scripts (IndicF5)."""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lingo.core import db, paths
from lingo.tts import hinglish, runner, script
from services.text_normalization import normalize_text

ROOT = Path(__file__).resolve().parents[2]
DEVANAGARI = re.compile(r"^[ऀ-ॿ]+$")


@pytest.fixture
def lingo_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path / "lingo")
    return tmp_path / "lingo"


@pytest.fixture
def client(lingo_dir):
    from api.routers import lingo as lingo_router

    app = FastAPI()
    app.include_router(lingo_router.router)
    return TestClient(app, client=("127.0.0.1", 5000))


def _kit_words() -> set[str]:
    sources = [ROOT / "docs/lingo/recording-kit/script.json", ROOT / "lingo/train/eval_set.v1.json",
               ROOT / "lingo/eval/bakeoff_set.v1.json",
               *map(Path, glob.glob(str(ROOT / "docs/lingo/manual-tests/*.json")))]
    words = set()
    for source in sources:
        doc = json.loads(source.read_text(encoding="utf-8"))
        for line in doc.get("lines") or (doc.get("script") or {}).get("lines") or []:
            words.update(m.group(0) for m in hinglish.LATIN_WORD.finditer(line.get("text", "")))
    return words


def test_the_word_list_is_well_formed_and_has_no_duplicate_keys():
    pairs = json.loads(hinglish.WORD_LIST.read_text(encoding="utf-8"),
                       object_pairs_hook=lambda kv: kv)
    words = dict(pairs)["words"]
    keys = [k for k, _ in words]
    assert len(keys) == len(set(keys)), "a word appears twice; JSON would keep only the last"
    for word, spelling in words:
        assert word == hinglish.check(word, spelling)
        assert DEVANAGARI.match(spelling), (word, spelling)
    listed, reviewed = hinglish.bundled()
    assert reviewed <= set(listed)


def test_every_english_word_in_our_scripts_is_in_the_list(lingo_dir):
    """The recording kit, the evaluation set and the manual tests never fall back to rules."""
    by_rules = {w for w in _kit_words() if hinglish.spell(w)["source"] == "rules"}
    assert not by_rules, sorted(by_rules)


def test_convert_replaces_only_latin_words(lingo_dir):
    text, found = hinglish.convert("आज हम fractions के बारे में पढ़ेंगे, let's start!")
    assert text == "आज हम फ्रैक्शन्स के बारे में पढ़ेंगे, लेट्स " + hinglish.by_rules("start") + "!"
    assert [f["source"] for f in found] == ["list", "list", "rules"]
    assert not any(f["reviewed"] for f in found)  # nothing reviewed yet
    assert hinglish.convert("सब हिंदी में") == ("सब हिंदी में", [])


@pytest.mark.parametrize(("word", "spelling", "source"), [
    ("OTP", "ओटीपी", "letters"), ("x", "एक्स", "letters"), ("Z", "ज़ेड", "letters"),
    ("A", "ए", "letters"), ("a", "अ", "list"), ("Answer", "आंसर", "list"),
    ("let’s", "लेट्स", "list"),
])
def test_letters_abbreviations_and_case(lingo_dir, word, spelling, source):
    entry = hinglish.spell(word)
    assert (entry["spelling"], entry["source"]) == (spelling, source)


def test_a_correction_wins_and_undoing_it_restores_the_list(lingo_dir):
    assert hinglish.spell("answer")["spelling"] == "आंसर"
    hinglish.save("Answer", "आन्सर")
    entry = hinglish.spell("answer")
    assert entry == {"word": "answer", "spelling": "आन्सर", "source": "custom", "reviewed": True}
    assert hinglish.unreviewed("answer") == []
    assert hinglish.remove("answer") and not hinglish.remove("answer")
    assert hinglish.spell("answer")["source"] == "list"


@pytest.mark.parametrize(("word", "spelling"), [("two words", "टू"), ("नमस्ते", "नमस्ते"),
                                                ("ok", "ok"), ("ok", "ओ के"), ("", "ओके")])
def test_invalid_words_and_spellings_are_refused(lingo_dir, word, spelling):
    with pytest.raises(hinglish.InvalidWord):
        hinglish.save(word, spelling)


@pytest.mark.parametrize(("word", "spelling"), [
    ("fractions", "फ्रैक्शन्स"), ("station", "स्टेशन"), ("teacher", "टीचर"), ("school", "स्कूल"),
    ("light", "लाइट"), ("cube", "क्यूब"), ("class", "क्लास"), ("bank", "बैंक"), ("code", "कोड"),
    ("time", "टाइम"), ("question", "क्वेश्चन"), ("happy", "हैपी"),
])
def test_rules_spell_common_patterns(word, spelling):
    assert hinglish.by_rules(word) == spelling


def _request(engine: str) -> runner.RunRequest:
    doc = {"id": "scr_0004", "kind": "generation", "language": "hi-en",
           "lines": [{"id": "l01", "text": "आज 3 fractions और एक zebra देखेंगे।", "emotion": "explaining",
                      "intensity": 2}]}
    return runner.RunRequest(script.parse(doc), engine=engine, profile_id="teacher_1")


def test_runner_gives_indicf5_devanagari_and_records_unreviewed_words(lingo_dir):
    request = _request("indicf5")
    form, _files, meta = runner.build_form(request, request.script.lines[0], normalize_text)
    assert "fractions" not in form["text"] and "फ्रैक्शन्स" in form["text"] and "तीन" in form["text"]
    assert form["text"] == meta["spoken_text"]
    assert meta["unreviewed_words"] == ["fractions", "zebra"]
    assert {e["word"]: e["source"] for e in meta["english_words"]} == {"fractions": "list", "zebra": "rules"}


def test_runner_leaves_other_engines_untouched(lingo_dir):
    request = _request("voxcpm2")
    form, _files, meta = runner.build_form(request, request.script.lines[0], normalize_text)
    assert "fractions" in form["text"] and "english_words" not in meta


def test_script_check_lists_unreviewed_words_for_indicf5_only(client):
    doc = _request("indicf5").script
    body = {"id": doc.id, "kind": "generation", "language": "hi-en",
            "lines": [{"id": "l01", "text": "एक zebra देखो", "emotion": "neutral", "intensity": 1}]}
    checked = client.post("/lingo/tts/scripts/validate", json={"script": body, "engine": "indicf5"}).json()
    assert checked["ok"] and checked["unreviewed_words"] == [
        {"line_id": "l01", "word": "zebra", "spelling": hinglish.by_rules("zebra"), "source": "rules"}]
    plain = client.post("/lingo/tts/scripts/validate", json={"script": body, "engine": "voxcpm2"}).json()
    assert "unreviewed_words" not in plain


def test_word_routes(client):
    listed = client.get("/lingo/hinglish-words").json()
    assert listed["unreviewed"] == len(listed["words"]) >= 500
    saved = client.put("/lingo/hinglish-words/Zebra", json={"spelling": "ज़ेब्रा"})
    assert saved.json() == {"word": "zebra", "spelling": "ज़ेब्रा", "reviewed": True, "source": "custom"}
    assert client.put("/lingo/hinglish-words/zebra", json={"spelling": "zebra"}).status_code == 422
    assert client.put("/lingo/hinglish-words/two%20words", json={"spelling": "टू"}).status_code == 422
    words = {w["word"]: w for w in client.get("/lingo/hinglish-words").json()["words"]}
    assert words["zebra"]["source"] == "custom" and words["answer"]["source"] == "list"
    assert client.delete("/lingo/hinglish-words/zebra").json() == {"deleted": True}
    assert client.delete("/lingo/hinglish-words/zebra").status_code == 404


def test_db_has_the_word_table(lingo_dir):
    with db.connect() as conn:
        names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        version = conn.execute("PRAGMA user_version").fetchone()[0]
    assert "hinglish_words" in names and version == db.SCHEMA_VERSION >= 5


def test_capital_a_before_an_english_word_is_the_article(lingo_dir):
    article, letter = hinglish.bundled()[0]["a"], hinglish.LETTER_NAMES["a"]
    assert hinglish.convert("A function is like a recipe")[0].split()[0] == article
    assert hinglish.convert("option A चुनो")[0].split()[1] == letter
    assert hinglish.convert("Answer A.")[0].split()[1] == letter + "."
