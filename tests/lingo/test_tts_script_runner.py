"""Track 1.2: scripts, the per-engine emotion mapping and the script runner."""

from __future__ import annotations

import asyncio
import json
import sqlite3

import pytest
from fastapi import FastAPI, Form, Response
from fastapi.testclient import TestClient

from core import db as core_db
from lingo.core import db as lingo_db
from lingo.core import paths
from lingo.tts import emotion as emotion_map
from lingo.tts import runner, script
from services.text_normalization import normalize_text

SCRIPT = {
    "id": "scr_0001",
    "kind": "generation",
    "language": "hi-en",
    "lines": [
        {"id": "l01", "text": "आज हम 5 examples देखेंगे।", "emotion": "explaining", "intensity": 2},
        {"id": "l02", "text": "बहुत बढ़िया!", "emotion": "praising", "intensity": 3, "seed": 42},
    ],
}


@pytest.fixture
def lingo_data(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path / "lingo")
    return tmp_path / "lingo"


class FakeEngine:
    def __init__(self, fail_on=()):
        self.calls: list[tuple[dict, dict | None]] = []
        self.fail_on = set(fail_on)

    async def __call__(self, form, files):
        self.calls.append((form, files))
        if form["seed"] in self.fail_on:
            raise runner.LineFailed("engine exploded")
        return b"RIFFfake", {"X-Seed": form["seed"], "X-Audio-Duration": "1.5", "X-Audio-Id": "a1"}


def _collect(gen) -> list[dict]:
    async def go():
        return [event async for event in gen]

    return asyncio.run(go())


def test_script_problems_cover_schema_taxonomy_and_duplicates():
    assert script.problems(SCRIPT) == []
    bad = json.loads(json.dumps(SCRIPT))
    bad["lines"][1]["id"] = "l01"
    bad["lines"][0]["emotion"] = "furious"
    found = [str(p) for p in script.problems(bad)]
    assert any("unknown emotion 'furious'" in p for p in found)
    assert any("duplicate line id 'l01'" in p for p in found)
    assert script.problems({"id": "x"})  # schema failure


def test_seeds_are_stable_unless_the_script_sets_one():
    parsed = script.parse(SCRIPT)
    assert parsed.lines[0].seed == script.default_seed("scr_0001", "l01")
    assert parsed.lines[1].seed == 42
    assert parsed.numbers == "hi"


def test_emotion_mapping_per_engine():
    vox = emotion_map.for_engine("voxcpm2", "praising", 3)
    assert vox.method == "instruct" and vox.direction == "very happy, praising"
    assert emotion_map.for_engine("voxcpm2", "neutral", 2).direction == ""
    cb = emotion_map.for_engine("chatterbox-hi", "excited", 3)
    assert cb.params == {"exaggeration": 1.0}
    assert emotion_map.for_engine("indicf5", "excited", 1).method == "emotion_reference"
    with pytest.raises(emotion_map.UnsupportedEngine):
        emotion_map.for_engine("nope", "neutral", 1)


def test_run_writes_takes_with_metadata_and_hindi_numbers(lingo_data):
    engine = FakeEngine()
    request = runner.RunRequest(script.parse(SCRIPT), engine="voxcpm2", profile_id="p1")
    events = _collect(runner.run(request, engine, normalize_text))

    assert [e["type"] for e in events] == ["progress", "progress", "done"]
    first_form = engine.calls[0][0]
    assert first_form["text"] == "आज हम पाँच examples देखेंगे।"
    assert first_form["emotion"] == "calm, clear teaching voice"
    assert first_form["profile_id"] == "p1" and first_form["wav_bits"] == "24"
    folder = lingo_data / "outputs" / "scr_0001" / "l02"
    assert (folder / "audio.wav").read_bytes() == b"RIFFfake"
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    assert meta["seed"] == 42 and meta["emotion"] == "praising"
    assert meta["emotion_direction"] == "very happy, praising"
    assert [m["line_id"] for m in runner.outputs("scr_0001")] == ["l01", "l02"]


def test_english_number_mode_and_line_subset(lingo_data):
    doc = dict(SCRIPT, numbers="en")
    engine = FakeEngine()
    request = runner.RunRequest(script.parse(doc), engine="voxcpm2", line_ids=("l01",))
    _collect(runner.run(request, engine, normalize_text))
    assert [c[0]["text"] for c in engine.calls] == ["आज हम five examples देखेंगे।"]
    with pytest.raises(ValueError):
        runner.selected_lines(runner.RunRequest(script.parse(SCRIPT), "voxcpm2", line_ids=("l99",)))


def test_takes_keep_the_raw_file_and_record_mastering(lingo_data):
    def fake_master(raw, target):
        target.write_bytes(raw.read_bytes() + b"-mastered")
        return {"output_i": -16.0, "within_spec": True}

    request = runner.RunRequest(script.parse(SCRIPT), engine="voxcpm2", line_ids=("l01",))
    _collect(runner.run(request, FakeEngine(), normalize_text, fake_master))
    folder = lingo_data / "outputs" / "scr_0001" / "l01"
    assert (folder / "raw.wav").read_bytes() == b"RIFFfake"
    assert (folder / "audio.wav").read_bytes() == b"RIFFfake-mastered"
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    assert meta["loudness"] == {"output_i": -16.0, "within_spec": True}


def test_a_mastering_failure_fails_only_that_line(lingo_data):
    def broken_master(raw, target):
        raise RuntimeError("ffmpeg gone")

    events = _collect(runner.run(runner.RunRequest(script.parse(SCRIPT), "voxcpm2"),
                                 FakeEngine(), normalize_text, broken_master))
    assert [e["type"] for e in events][-1] == "error"
    assert "mastering failed" in events[-2]["reason"]


def test_failed_lines_are_reported_and_all_failing_is_an_error(lingo_data):
    parsed = script.parse(SCRIPT)
    some = _collect(runner.run(runner.RunRequest(parsed, "voxcpm2"), FakeEngine(fail_on={"42"}), normalize_text))
    assert some[-1]["type"] == "done" and some[-1]["failed"][0]["line_id"] == "l02"
    seeds = {str(line.seed) for line in parsed.lines}
    every = _collect(runner.run(runner.RunRequest(parsed, "voxcpm2"), FakeEngine(fail_on=seeds), normalize_text))
    assert every[-1]["type"] == "error"


def test_reference_engines_use_the_voice_clip_for_that_emotion(lingo_data):
    clip = lingo_data / "refs" / "excited.wav"
    clip.parent.mkdir(parents=True)
    clip.write_bytes(b"RIFF")
    with lingo_db.connect() as conn:
        conn.execute(
            "INSERT INTO emotion_refs VALUES (?, ?, ?, ?, ?)",
            ("p1", "praising", str(clip), "शाबाश", lingo_db.now()),
        )
    request = runner.RunRequest(script.parse(SCRIPT), engine="indicf5", profile_id="p1", line_ids=("l02",))
    form, files, meta = runner.build_form(request, request.script.lines[1], normalize_text)
    assert files == {"ref_audio": str(clip)} and form["ref_text"] == "शाबाश"
    assert "emotion" not in form and meta["emotion_reference"] == str(clip)


# ── best of several takes ──────────────────────────────────────────────────


def test_best_of_n_keeps_the_take_the_checks_like_best(lingo_data):
    engine = FakeEngine()
    seen: list[tuple] = []
    quality = {0: {"cer": 0.4, "sane": False}, 1: {"cer": 0.02, "sane": True, "prosody_match": 0.9},
               2: {"cer": 0.02, "sane": True, "prosody_match": 0.3}}

    def score(path, spoken, emotion, adapter):
        number = int(path.stem.split("-")[1]) - 1
        seen.append((path.name, spoken, emotion, adapter))
        if number == 2 and emotion == "praising":
            raise RuntimeError("scorer crashed")
        return quality[number]

    request = runner.RunRequest(script.parse(SCRIPT), engine="voxcpm2", takes=3)
    events = _collect(runner.run(request, engine, normalize_text, score=score))
    assert events[-1]["type"] == "done" and len(engine.calls) == 6
    l02 = [int(c[0]["seed"]) for c in engine.calls[3:]]
    assert l02 == [42, 42 + 7919, 42 + 2 * 7919]  # distinct, reproducible
    assert seen[0] == ("take-1.wav", "आज हम पाँच examples देखेंगे।", "explaining", None)
    meta = json.loads((lingo_data / "outputs" / "scr_0001" / "l02" / "meta.json").read_text(encoding="utf-8"))
    assert meta["best_take"] == 2 and meta["seed"] == 42 + 7919
    assert [t["take"] for t in meta["takes"]] == [1, 2, 3]
    assert meta["takes"][2]["problems"] == ["not scored: RuntimeError"]
    takes = sorted(p.name for p in (lingo_data / "outputs" / "scr_0001" / "l02" / "takes").iterdir())
    assert takes == ["take-1.wav", "take-2.wav", "take-3.wav"]
    # A second run with fewer takes leaves no stale take behind.
    request = runner.RunRequest(script.parse(SCRIPT), engine="voxcpm2", takes=2, line_ids=("l02",))
    _collect(runner.run(request, FakeEngine(), normalize_text, score=score))
    assert sorted(p.name for p in (lingo_data / "outputs" / "scr_0001" / "l02" / "takes").iterdir()) == [
        "take-1.wav", "take-2.wav"]


def test_one_take_without_a_scorer(lingo_data):
    engine = FakeEngine()
    request = runner.RunRequest(script.parse(SCRIPT), engine="voxcpm2", takes=3)
    _collect(runner.run(request, engine, normalize_text))
    assert len(engine.calls) == 2
    meta = json.loads((lingo_data / "outputs" / "scr_0001" / "l01" / "meta.json").read_text(encoding="utf-8"))
    assert "takes" not in meta


# ── HTTP: validate, run through /generate in-process, stream, read back ──────

def _app_with_fake_generate(calls: list, monkeypatch) -> FastAPI:
    from api.routers import lingo as lingo_router
    from api.routers.lingo import tts as tts_router

    # The fake takes are not audio; mastering has its own tests.
    monkeypatch.setattr(tts_router, "_master", lambda: None)
    # One take per line unless a test installs the quality checks.
    from lingo.eval import scorers

    monkeypatch.setattr(scorers, "status", lambda: {"ready": False})

    app = FastAPI()
    app.include_router(lingo_router.router)

    @app.post("/generate")
    async def fake_generate(text: str = Form(...), seed: str = Form(...), engine: str = Form(...),
                            emotion: str | None = Form(None)):
        calls.append({"text": text, "seed": seed, "engine": engine, "emotion": emotion})
        return Response(b"RIFFfromapp", media_type="audio/wav",
                        headers={"X-Seed": seed, "X-Audio-Duration": "2.0", "X-Audio-Id": "x"})

    return app


@pytest.fixture
def job_db(tmp_path, monkeypatch):
    path = str(tmp_path / "omnivoice.db")
    monkeypatch.setattr(core_db, "DB_PATH", path)
    with sqlite3.connect(path) as conn:
        conn.executescript(core_db._BASE_SCHEMA)


def test_http_run_generates_every_line_through_generate(lingo_data, job_db, monkeypatch):
    calls: list = []
    with TestClient(_app_with_fake_generate(calls, monkeypatch), client=("127.0.0.1", 5000)) as client:
        assert client.post("/lingo/tts/scripts/validate", json={"script": SCRIPT}).json()["ok"] is True
        res = client.post("/lingo/tts/scripts/run", json={"script": SCRIPT, "engine": "voxcpm2"})
        assert res.status_code == 200, res.text
        task_id = res.json()["task_id"]
        body = client.get(f"/lingo/tasks/stream/{task_id}").text
        assert '"type": "done"' in body
        assert [c["seed"] for c in calls] == [str(script.default_seed("scr_0001", "l01")), "42"]
        listed = client.get("/lingo/tts/scripts/scr_0001/outputs").json()["lines"]
        assert len(listed) == 2
        audio = client.get("/lingo/tts/scripts/scr_0001/lines/l01/audio")
        assert audio.status_code == 200 and audio.content == b"RIFFfromapp"
        assert client.get("/lingo/tts/scripts/scr_0001/lines/l09/audio").status_code == 404
        assert client.get("/lingo/tts/scripts/..%2Fx/outputs").status_code in (400, 404)


@pytest.mark.model_licence_gate  # real licence enforcement, see tests/conftest.py
def test_http_run_refuses_invalid_scripts_and_blocked_engines(lingo_data, job_db, monkeypatch):
    monkeypatch.setenv("LINGO_COMMERCIAL_ONLY", "1")
    with TestClient(_app_with_fake_generate([], monkeypatch), client=("127.0.0.1", 5000)) as client:
        bad = client.post("/lingo/tts/scripts/run", json={"script": {"id": "x"}})
        assert bad.status_code == 422
        blocked = client.post("/lingo/tts/scripts/run", json={"script": SCRIPT, "engine": "omnivoice"})
        assert blocked.status_code == 403


def test_http_best_of_n_needs_the_quality_checks(lingo_data, job_db, monkeypatch):
    with TestClient(_app_with_fake_generate([], monkeypatch), client=("127.0.0.1", 5000)) as client:
        res = client.post("/lingo/tts/scripts/run", json={"script": SCRIPT, "engine": "voxcpm2", "takes": 3})
        assert res.status_code == 409 and "quality checks" in res.json()["detail"]
        res = client.post("/lingo/tts/scripts/run", json={"script": SCRIPT, "engine": "voxcpm2"})
        assert res.status_code == 200 and res.json()["takes"] == 1
        assert client.post("/lingo/tts/scripts/run", json={"script": SCRIPT, "takes": 9}).status_code == 422
