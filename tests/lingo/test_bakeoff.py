"""Track 1.7: the listening-test bake-off (generate, score, sum up, report)."""

from __future__ import annotations

import asyncio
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
from lingo.eval import bakeoff, scorers
from lingo.tts import runner
from services.text_normalization import normalize_text

LINES = ("l01", "l03", "l09")


@pytest.fixture
def lingo_data(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path / "lingo")
    return tmp_path / "lingo"


def _wav(seconds: float = 1.0, rate: int = 24_000) -> bytes:
    t = np.arange(int(seconds * rate)) / rate
    buffer = io.BytesIO()
    sf.write(buffer, (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), rate, format="WAV")
    return buffer.getvalue()


class FakeEngine:
    def __init__(self, fail_engine: str | None = None, fail_seed: str | None = None):
        self.calls: list[dict] = []
        self.fail_engine, self.fail_seed = fail_engine, fail_seed

    async def __call__(self, form, files):
        self.calls.append(form)
        if form["engine"] == self.fail_engine or form["seed"] == self.fail_seed:
            raise runner.LineFailed("engine exploded")
        return _wav(), {"X-Seed": form["seed"], "X-Audio-Duration": "1.0"}


class FakeScorer:
    def __init__(self, results: dict | None = None):
        self.scored: list[tuple] = []
        self.results = results or {}

    def embed(self, audio):
        return np.ones(4, dtype=np.float32)

    def score(self, path, spoken, *, emotion=None, voice=None):
        engine, line = path.parent.parent.name, path.parent.name
        self.scored.append((engine, line, spoken, emotion, voice))
        result = self.results.get((engine, line), {"sane": True, "cer": 0.05, "sim": 0.7})
        if isinstance(result, Exception):
            raise result
        return {"duration_s": 1.0, "problems": [], "dnsmos": {"ovrl": 3.2}, "transcript": "x", **result}


def _collect(gen) -> list[dict]:
    async def go():
        return [event async for event in gen]

    return asyncio.run(go())


def _clip(tmp_path):
    path = tmp_path / "voice.wav"
    path.write_bytes(_wav(2.0))
    return path


# ── Runs ─────────────────────────────────────────────────────────────────────

def test_create_uses_the_set_engines_and_every_line(lingo_data):
    run = bakeoff.create("2ecdb918", now=1797060000)
    assert run.engines == ("voxcpm2", "indicf5", "chatterbox-hi")
    assert len(run.line_ids) == 48 and run.set_version == 1
    assert bakeoff.RUN_ID.fullmatch(run.run_id)
    assert bakeoff.load(run.run_id) == run
    again = bakeoff.create("2ecdb918", now=1797060000)  # same second: next id
    assert again.run_id != run.run_id
    assert [r["run_id"] for r in bakeoff.runs()] == [again.run_id, run.run_id]


def test_create_refuses_unknown_lines_and_bad_ids(lingo_data):
    with pytest.raises(ValueError, match="l99"):
        bakeoff.create("v", line_ids=["l01", "l99"])
    with pytest.raises(ValueError, match="engine"):
        bakeoff.create("v", engines=["../x"])
    with pytest.raises(bakeoff.UnknownRun):
        bakeoff.load("../etc")
    with pytest.raises(bakeoff.UnknownRun):
        bakeoff.load("bo_20000101_000000")


def test_generate_gives_each_engine_its_own_folder_and_same_seeds(lingo_data):
    run = bakeoff.create("v1", engines=["voxcpm2", "chatterbox-hi"], line_ids=LINES)
    engine = FakeEngine()
    events = _collect(bakeoff.generate(run, engine, normalize_text, None))
    assert [e["type"] for e in events if e["type"] != "progress"] == ["engine_done", "engine_done"]
    for name in run.engines:
        for line_id in LINES:
            meta = json.loads((bakeoff.take_dir(run, name, line_id) / "meta.json").read_text(encoding="utf-8"))
            assert meta["engine"] == name and meta["generation_s"] >= 0
    seeds = {e: [c["seed"] for c in engine.calls if c["engine"] == e] for e in run.engines}
    assert seeds["voxcpm2"] == seeds["chatterbox-hi"] == ["1001", "1003", "1009"]
    # The normal outputs folder is untouched.
    assert not (paths.outputs_dir() / "scr_7001").exists()


def test_one_engine_failing_does_not_stop_the_others_and_resume_fills_gaps(lingo_data):
    run = bakeoff.create("v1", engines=["voxcpm2", "indicf5"], line_ids=LINES)
    events = _collect(bakeoff.generate(run, FakeEngine(fail_engine="voxcpm2", fail_seed="1009"),
                                       normalize_text, None))
    kinds = [(e["type"], e["engine"]) for e in events if e["type"] in ("engine_done", "engine_failed")]
    assert kinds == [("engine_failed", "voxcpm2"), ("engine_done", "indicf5")]
    assert bakeoff.missing_takes(run, "voxcpm2") == list(LINES)
    assert bakeoff.missing_takes(run, "indicf5") == ["l09"]

    retry = FakeEngine()
    _collect(bakeoff.generate(bakeoff.load(run.run_id), retry, normalize_text, None))
    assert [(c["engine"], c["seed"]) for c in retry.calls] == [
        ("voxcpm2", "1001"), ("voxcpm2", "1003"), ("voxcpm2", "1009"), ("indicf5", "1009")]
    skipped = _collect(bakeoff.generate(run, FakeEngine(), normalize_text, None))
    assert all(e.get("skipped") for e in skipped)


def test_indicf5_takes_get_english_words_in_devanagari(lingo_data):
    run = bakeoff.create("v1", engines=["indicf5", "voxcpm2"], line_ids=["l09"])
    engine = FakeEngine()
    _collect(bakeoff.generate(run, engine, normalize_text, None))
    by_engine = {c["engine"]: c["text"] for c in engine.calls}
    assert "pizza" in by_engine["voxcpm2"] and "pizza" not in by_engine["indicf5"]
    assert "आठ" in by_engine["indicf5"]  # numbers read in Hindi for every engine


# ── Scoring ──────────────────────────────────────────────────────────────────

def test_score_run_scores_each_take_once_against_the_voice(lingo_data, tmp_path):
    run = bakeoff.create("v1", engines=["voxcpm2", "indicf5"], line_ids=LINES)
    _collect(bakeoff.generate(run, FakeEngine(fail_seed="1009"), normalize_text, None))
    scorer = FakeScorer()
    progress: list[dict] = []
    assert bakeoff.score_run(run, scorer, [_clip(tmp_path)], progress.append) == 4
    assert {(e, line) for e, line, *_ in scorer.scored} == {(e, line) for e in run.engines for line in ("l01", "l03")}
    assert all(voice.embedding is not None for *_, voice in scorer.scored)
    assert [p["phase"] for p in progress] == ["score"] * 4
    spoken = {(e, line): text for e, line, text, *_ in scorer.scored}
    assert spoken[("indicf5", "l01")] != spoken[("voxcpm2", "l01")]  # what each engine was asked to say
    assert bakeoff.score_run(run, scorer, [_clip(tmp_path)]) == 0


def test_a_take_that_fails_scoring_is_recorded_not_fatal(lingo_data, tmp_path):
    run = bakeoff.create("v1", engines=["voxcpm2"], line_ids=LINES)
    _collect(bakeoff.generate(run, FakeEngine(), normalize_text, None))
    scorer = FakeScorer({("voxcpm2", "l03"): RuntimeError("bad audio")})
    bakeoff.score_run(run, scorer, [_clip(tmp_path)])
    score = json.loads((bakeoff.take_dir(run, "voxcpm2", "l03") / "score.json").read_text(encoding="utf-8"))
    assert score["sane"] is False and "bad audio" in score["problems"][0]

    missing = FakeScorer({("voxcpm2", "l01"): scorers.ScorerUnavailable("not downloaded")})
    (bakeoff.take_dir(run, "voxcpm2", "l01") / "score.json").unlink()
    with pytest.raises(scorers.ScorerUnavailable):
        bakeoff.score_run(run, missing, [_clip(tmp_path)])


# ── Summing up and the report ────────────────────────────────────────────────

def _scored_run(tmp_path, results: dict, fail_seed: str | None = None):
    run = bakeoff.create("v1", engines=["voxcpm2", "indicf5"], line_ids=LINES)
    _collect(bakeoff.generate(run, FakeEngine(fail_seed=fail_seed), normalize_text, None))
    bakeoff.score_run(run, FakeScorer(results), [_clip(tmp_path)])
    return run


def test_summary_counts_failed_generation_as_unusable(lingo_data, tmp_path):
    run = _scored_run(tmp_path, {("indicf5", "l03"): {"sane": False, "cer": 0.5, "problems": ["words"]}},
                      fail_seed="1009")
    summary = bakeoff.summarize(run)
    vox, indic = summary["overall"]["engines"]["voxcpm2"], summary["overall"]["engines"]["indicf5"]
    assert (vox["lines"], vox["generated"], vox["usable_pct"]) == (3, 2, 66.7)
    assert indic["usable_pct"] == 33.3 and indic["problems"] == {"words": 1}
    assert vox["rtf"] is not None and vox["dnsmos"] == 3.2
    assert summary["overall"]["leader"] == "voxcpm2"
    assert set(summary["by_emotion"]) == {"neutral", "explaining"}
    assert summary["by_kind"]["numbers"]["engines"]["indicf5"]["lines"] == 2


def test_leader_prefers_usable_then_words_then_voice():
    def stats(usable, cer, sim):
        return {"scored": 1, "usable_pct": usable, "cer": cer, "sim": sim}

    assert bakeoff.leader({"a": stats(90, 0.1, 0.5), "b": stats(95, 0.3, 0.4)}) == "b"
    assert bakeoff.leader({"a": stats(90, 0.1, 0.5), "b": stats(90, 0.2, 0.9)}) == "a"
    assert bakeoff.leader({"a": stats(90, 0.1, 0.5), "b": stats(90, 0.1, 0.6)}) == "b"
    assert bakeoff.leader({"a": {"scored": 0, "usable_pct": None, "cer": None, "sim": None}}) is None


def test_report_lists_engines_groups_and_problem_takes(lingo_data, tmp_path):
    run = _scored_run(tmp_path, {("indicf5", "l03"): {"sane": False, "cer": 0.5, "problems": ["words"],
                                                     "transcript": "गलत | शब्द"}}, fail_seed="1009")
    bakeoff.write_report(run)
    report = (run.folder / "report.md").read_text(encoding="utf-8")
    assert "| | VoxCPM2 | IndicF5 |" in report
    assert "Best by the automatic checks:** VoxCPM2" in report
    assert "| IndicF5 | l03 | wrong, missing or extra words | गलत / शब्द |" in report
    assert "| VoxCPM2 | l09 | not generated |" in report
    assert "Numbers, money, dates" in report
    assert json.loads((run.folder / "summary.json").read_text(encoding="utf-8"))["run"]["run_id"] == run.run_id


# ── HTTP ─────────────────────────────────────────────────────────────────────

@pytest.fixture
def app_db(tmp_path, monkeypatch):
    import core.config

    path = str(tmp_path / "omnivoice.db")
    monkeypatch.setattr(core_db, "DB_PATH", path)
    voices = tmp_path / "voices"
    voices.mkdir()
    (voices / "v1.wav").write_bytes(_wav(2.0))
    monkeypatch.setattr(core.config, "VOICES_DIR", str(voices))
    with sqlite3.connect(path) as conn:
        conn.executescript(core_db._BASE_SCHEMA)
        conn.execute("INSERT INTO voice_profiles (id, name, ref_audio_path, ref_text) VALUES "
                     "('v1', 'hindi', 'v1.wav', 'नमस्ते')")
        conn.execute("INSERT INTO voice_profiles (id, name, ref_audio_path) VALUES ('v2', 'gone', '../x.wav')")


def _app(monkeypatch, ready: bool = True) -> FastAPI:
    from api.routers import lingo as lingo_router
    from api.routers.lingo import tts as tts_router
    from services import model_lifecycle

    monkeypatch.setattr(tts_router, "_master", lambda: None)
    monkeypatch.setattr(scorers, "status", lambda: {"ready": ready})
    fake = FakeScorer()
    monkeypatch.setattr(scorers, "get", lambda normalize=None: fake)
    monkeypatch.setattr(scorers, "release", lambda: None)

    async def unload_all():
        return {}

    monkeypatch.setattr(model_lifecycle, "unload_all", unload_all)
    app = FastAPI()
    app.include_router(lingo_router.router)

    @app.post("/generate")
    async def fake_generate(text: str = Form(...), seed: str = Form(...), engine: str = Form(...)):
        return Response(_wav(), media_type="audio/wav", headers={"X-Seed": seed, "X-Audio-Duration": "1.0"})

    return app


def test_http_bakeoff_generates_scores_and_reports(lingo_data, app_db, monkeypatch):
    with TestClient(_app(monkeypatch), client=("127.0.0.1", 5000)) as client:
        res = client.post("/lingo/eval/bakeoff", json={"profile_id": "v1", "engines": ["voxcpm2", "indicf5"],
                                                        "line_ids": list(LINES)})
        assert res.status_code == 200, res.text
        started = res.json()
        body = client.get(f"/lingo/tasks/stream/{started['task_id']}").text
        assert '"phase": "score"' in body and '"type": "done"' in body
        run_id = started["run_id"]
        assert (paths.data_dir() / "bakeoff" / run_id / "report.md").is_file()
        summary = client.get(f"/lingo/eval/bakeoff/{run_id}").json()
        assert summary["overall"]["engines"]["indicf5"]["scored"] == 3
        assert client.get("/lingo/eval/bakeoff").json()["runs"][0]["report"] is True

        again = client.post("/lingo/eval/bakeoff", json={"run_id": run_id})
        assert again.status_code == 200 and again.json()["engines"] == ["voxcpm2", "indicf5"]


def test_http_bakeoff_refusals(lingo_data, app_db, monkeypatch):
    with TestClient(_app(monkeypatch), client=("127.0.0.1", 5000)) as client:
        assert client.post("/lingo/eval/bakeoff", json={}).status_code == 422
        assert client.post("/lingo/eval/bakeoff", json={"profile_id": "nobody"}).status_code == 404
        assert client.post("/lingo/eval/bakeoff", json={"profile_id": "v2"}).status_code == 422
        assert client.post("/lingo/eval/bakeoff", json={"profile_id": "v1", "engines": ["nope"]}).status_code == 422
        assert client.post("/lingo/eval/bakeoff", json={"profile_id": "v1", "line_ids": ["l99"]}).status_code == 422
        assert client.post("/lingo/eval/bakeoff", json={"run_id": "bo_20000101_000000"}).status_code == 404
        assert client.get("/lingo/eval/bakeoff/bo_20000101_000000").status_code == 404
        assert client.get("/lingo/eval/bakeoff/..%2Fx").status_code in (404, 422)
    with TestClient(_app(monkeypatch, ready=False), client=("127.0.0.1", 5000)) as client:
        res = client.post("/lingo/eval/bakeoff", json={"profile_id": "v1"})
        assert res.status_code == 409 and "quality checks" in res.json()["detail"]


@pytest.mark.model_licence_gate  # real licence enforcement, see tests/conftest.py
def test_http_bakeoff_refuses_blocked_engines(lingo_data, app_db, monkeypatch):
    monkeypatch.setenv("LINGO_COMMERCIAL_ONLY", "1")
    with TestClient(_app(monkeypatch), client=("127.0.0.1", 5000)) as client:
        res = client.post("/lingo/eval/bakeoff", json={"profile_id": "v1", "engines": ["omnivoice"]})
        assert res.status_code == 403
