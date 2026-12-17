"""Directing plain text (lingo.tts.director), joining the passage (lingo.tts.assemble)."""

from __future__ import annotations

import io
import json
import sqlite3

import numpy as np
import pytest
import soundfile as sf
from fastapi import FastAPI, Form, Response
from fastapi.testclient import TestClient

from core import db as core_db
from lingo.core import paths
from lingo.eval import director_eval
from lingo.tts import assemble, director, script


class FakeLLM:
    """Answers from a queue; a string is the raw answer, a list becomes sentences."""

    model = "fake"

    def __init__(self, *answers):
        self.answers = list(answers)
        self.asked: list[list[dict]] = []

    def ask(self, messages):
        self.asked.append(messages)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, str):
            return answer
        return json.dumps({"sentences": [
            {"text": t, "emotion": e, "intensity": i, "new_topic": bool(rest and rest[0])}
            for t, e, i, *rest in answer]})

    def release(self):
        pass


TEXT = "आज हम fractions सीखेंगे क्या आपने pizza काटा है"
GOOD = [("आज हम fractions सीखेंगे।", "explaining", 2), ("क्या आपने pizza काटा है?", "questioning", 2)]


def test_words_ignore_only_the_punctuation_the_model_may_add():
    assert director.words("अगर हाँ, तो आप जानते हैं! Well-known?") == \
        ["अगर", "हाँ", "तो", "आप", "जानते", "हैं", "well", "known"]
    assert director.words("कीजिए") == ["कीजिए"]  # vowel signs stay part of the word
    assert director.words("₹15") == ["₹15"]


def test_the_model_punctuates_and_picks_emotions_and_every_sentence_ends():
    llm = FakeLLM([("आज हम fractions सीखेंगे", "explaining", 2), ("क्या आपने pizza काटा है?", "questioning", 2)])
    [paragraph] = director.direct(TEXT, llm)
    assert paragraph.source == "llm:fake" and paragraph.warnings == []
    assert [s.text for s in paragraph.sentences] == ["आज हम fractions सीखेंगे।", "क्या आपने pizza काटा है?"]
    assert director.terminate("I am reading") == "I am reading." and director.terminate("ठीक है,") == "ठीक है।"
    assert director.terminate("कौन सा है ? ।") == "कौन सा है?" and director.terminate("वो है Jupiter। ।") == "वो है Jupiter।"


def test_an_answer_that_changes_a_word_is_retried_then_falls_back_to_rules():
    reworded = [("आज हम भिन्न सीखेंगे।", "explaining", 2), ("क्या आपने pizza काटा है?", "questioning", 2)]
    llm = FakeLLM(reworded, GOOD)
    [paragraph] = director.direct(TEXT, llm)
    assert paragraph.source == "llm:fake" and len(llm.asked) == 2
    assert "word 3 changed" in llm.asked[1][-1]["content"]  # the model is told what it changed

    # Two answers that change too many words to trust: the rules direct it.
    llm = FakeLLM([("बिल्कुल अलग शब्द।", "explaining", 2)], "not json")
    [paragraph] = director.direct(TEXT, llm)
    assert paragraph.source == "rules" and "changed the text twice" in paragraph.warnings[0]
    assert director.words(" ".join(s.text for s in paragraph.sentences)) == director.words(TEXT)


def test_a_slightly_changed_answer_keeps_its_breaks_but_the_original_words():
    text = "आज हम solar system पढ़ेंगे हमारे center में sun है और planets घूमते हैं क्या आप जानते हैं"
    added = [("आज हम solar system पढ़ेंगे।", "explaining", 2),
             ("हमारे center में sun है, और planets घूमते है हैं।", "explaining", 2),  # "है" added
             ("क्या आप जानते हैं?", "questioning", 2)]
    llm = FakeLLM(added, added)
    [paragraph] = director.direct(text, llm)
    assert paragraph.source == "llm:fake" and "repaired" in paragraph.warnings[-1]
    assert [(s.text, s.emotion) for s in paragraph.sentences] == [
        ("आज हम solar system पढ़ेंगे।", "explaining"),
        ("हमारे center में sun है, और planets घूमते हैं।", "explaining"),
        ("क्या आप जानते हैं?", "questioning")]
    assert director.words(" ".join(s.text for s in paragraph.sentences)) == director.words(text)


def test_without_ollama_every_paragraph_uses_the_rules_and_it_is_asked_once():
    llm = FakeLLM(director.ModelUnreachable("Ollama is not reachable"))
    found = director.direct("पहला paragraph है\n\nदूसरा paragraph है", llm)
    assert [p.source for p in found] == ["rules", "rules"] and len(llm.asked) == 1
    assert "not reachable" in found[0].warnings[0]


def test_unknown_emotions_and_intensities_become_the_defaults():
    llm = FakeLLM([("आज हम fractions सीखेंगे।", "furious", 7), ("क्या आपने pizza काटा है?", "questioning", 2)])
    [paragraph] = director.direct(TEXT, llm)
    assert (paragraph.sentences[0].emotion, paragraph.sentences[0].intensity) == ("explaining", 2)
    assert "furious" in paragraph.warnings[0]


def test_the_rules_split_on_punctuation_and_length_and_read_clear_cues():
    found = director.rules("शाबाश, बिल्कुल सही! क्या आप तैयार हैं? " + " ".join(["शब्द"] * 30))
    assert [s.emotion for s in found.sentences][:2] == ["praising", "questioning"]
    assert all(len(s.text.split()) <= director.MAX_SENTENCE_WORDS for s in found.sentences)
    assert director.rule_emotion("कोई बात नहीं, फिर से करते हैं")[0] == "empathetic"
    assert director.rule_emotion("ध्यान दीजिए ये ज़रूरी है")[0] == "serious"
    assert director.rule_emotion("ये एक triangle है")[0] == "explaining"


def test_units_join_same_emotion_sentences_and_plan_the_pauses():
    S = director.Sentence
    found = [
        director.Paragraph([S("एक।"), S("दो।"), S("तीन?", "questioning")], "rules"),
        director.Paragraph([S("नया topic।", new_topic=True), S("x" * 199)], "rules"),
    ]
    lines = director.units(found)
    assert [(line["text"], line["pause"]) for line in lines] == [
        ("एक। दो।", "sentence"), ("तीन?", "topic"), ("नया topic।", "sentence"), ("x" * 199, "end")]


def test_a_directed_script_is_valid_and_old_scripts_still_are(lingo_data):
    llm = FakeLLM(GOOD, [("शाबाश!", "praising", 3)])
    document = director.script(TEXT + "\n\nशाबाश", llm, title="Fractions")
    assert script.problems(document) == []
    assert document["direction"] == {"source": "llm:fake", "paragraphs": ["llm:fake", "llm:fake"], "warnings": []}
    assert [(line["id"], line["emotion"], line["pause_after_ms"]) for line in document["lines"]] == [
        ("l001", "explaining", 350), ("l002", "questioning", 700), ("l003", "praising", 0)]
    assert script.parse(document).lines[1].pause_after_ms == 700
    assert document["id"] == director.script_id_for(TEXT + "\n\nशाबाश")
    with pytest.raises(ValueError):
        director.script("   ", None)


def test_the_test_set_and_its_scoring_are_consistent():
    items = json.loads(director_eval.SET.read_text(encoding="utf-8"))["items"]
    assert len(items) == 15 and len({i["id"] for i in items}) == 15
    # The key scored against itself is perfect.
    perfect = [[list(s) for s in p] for p in items[14]["paragraphs"]]
    answers = [[tuple(s) for s in p] for p in perfect]
    report = director_eval.evaluate(FakeLLM(*answers), [items[14]])
    assert report["summary"] == {"items": 1, "sentence_f1": 1.0, "comma_f1": 1.0, "question_recall": 1.0,
                                 "emotion_accuracy": 1.0, "model_share": 1.0}
    rules = director_eval.evaluate(None, items)["summary"]
    assert rules["model_share"] == 0.0 and rules["items"] == 15


# ── Joining the passage ────────────────────────────────────────────────────

@pytest.fixture
def lingo_data(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path / "lingo")
    return tmp_path / "lingo"


def _wav(seconds: float, rate: int = 48000) -> bytes:
    """A take like a real one: a quiet noise floor, speech (a tone) in the middle."""
    t = np.arange(int(seconds * rate)) / rate
    speech = (t > 0.25 * seconds) & (t < 0.75 * seconds)
    audio = 0.3 * np.sin(2 * np.pi * 220 * t) * speech + 0.001 * np.random.default_rng(0).standard_normal(len(t))
    buffer = io.BytesIO()
    sf.write(buffer, audio.astype(np.float32), rate, format="WAV", subtype="PCM_24")
    return buffer.getvalue()


DIRECTED = {"id": "scr_0042", "kind": "lesson", "language": "hi-en", "lines": [
    {"id": "l001", "text": "एक।", "emotion": "explaining", "intensity": 2, "pause_after_ms": 500},
    {"id": "l002", "text": "दो?", "emotion": "questioning", "intensity": 2, "pause_after_ms": 0},
]}


def test_assemble_joins_the_lines_with_their_pauses(lingo_data):
    parsed = script.parse(DIRECTED)
    with pytest.raises(assemble.AssemblyFailed, match="l001, l002"):
        assemble.assemble(parsed)
    for line_id, seconds in (("l001", 1.0), ("l002", 0.5)):
        folder = paths.outputs_dir() / "scr_0042" / line_id
        folder.mkdir(parents=True)
        (folder / "audio.wav").write_bytes(_wav(seconds))
    report = assemble.assemble(parsed)
    audio, rate = sf.read(assemble.passage_path("scr_0042"))
    assert rate == 48000 and len(audio) == 48000 + 24000 + 24000
    assert [(t["line_id"], t["start_s"], t["end_s"]) for t in report["lines"]] == [
        ("l001", 0.0, 1.0), ("l002", 1.5, 2.0)]
    gap = audio[48000 + 2400:48000 + 21600]
    assert 0 < np.abs(gap).max() < 0.05  # room tone, not dead air and not speech
    assert json.loads((paths.outputs_dir() / "scr_0042" / "timing.json").read_text(encoding="utf-8"))[
        "duration_s"] == 2.0


# ── HTTP ───────────────────────────────────────────────────────────────────

@pytest.fixture
def job_db(tmp_path, monkeypatch):
    path = str(tmp_path / "omnivoice.db")
    monkeypatch.setattr(core_db, "DB_PATH", path)
    with sqlite3.connect(path) as conn:
        conn.executescript(core_db._BASE_SCHEMA)


def _app(monkeypatch) -> FastAPI:
    from api.routers import lingo as lingo_router
    from api.routers.lingo import tts as tts_router
    from lingo.eval import scorers

    monkeypatch.setattr(tts_router, "_master", lambda: None)
    monkeypatch.setattr(scorers, "status", lambda: {"ready": False})
    app = FastAPI()
    app.include_router(lingo_router.router)

    @app.post("/generate")
    async def fake_generate(text: str = Form(...), seed: str = Form(...)):
        return Response(_wav(0.4), media_type="audio/wav", headers={"X-Seed": seed, "X-Audio-Duration": "0.4"})

    return app


def test_http_direct_then_run_joins_the_passage(lingo_data, job_db, monkeypatch):
    with TestClient(_app(monkeypatch), client=("127.0.0.1", 5000)) as client:
        res = client.post("/lingo/tts/direct", json={"text": "शाबाश बहुत बढ़िया\n\nअब अगला सवाल", "use_model": False,
                                                     "script_id": "scr_0077"})
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["problems"] == [] and body["script"]["direction"]["source"] == "rules"
        assert [line["emotion"] for line in body["script"]["lines"]] == ["praising", "explaining"]
        assert client.get("/lingo/tts/scripts/scr_0077/passage").status_code == 404

        task = client.post("/lingo/tts/scripts/run", json={"script": body["script"], "engine": "voxcpm2"}).json()
        stream = client.get(f"/lingo/tasks/stream/{task['task_id']}").text
        events = [json.loads(chunk[6:]) for chunk in stream.split("\n\n") if chunk.startswith("data: ")]
        passage = next(e for e in events if e["type"] == "passage")
        assert passage["duration_s"] == pytest.approx(0.4 + 0.7 + 0.4, abs=0.002)
        audio = client.get("/lingo/tts/scripts/scr_0077/passage")
        assert audio.status_code == 200 and audio.content[:4] == b"RIFF"

        again = client.post("/lingo/tts/scripts/assemble", json={"script": body["script"]})
        assert again.status_code == 200 and len(again.json()["lines"]) == 2
        assert client.post("/lingo/tts/direct", json={"text": ""}).status_code == 422
