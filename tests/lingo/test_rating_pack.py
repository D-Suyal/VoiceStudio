"""Track 1.7: the listeners' blind rating pack, their results, and the summary."""

from __future__ import annotations

import asyncio
import io
import json
import re
import sqlite3

import numpy as np
import pytest
import soundfile as sf
from fastapi import FastAPI, Form, Response
from fastapi.testclient import TestClient

from core import db as core_db
from lingo.core import paths
from lingo.eval import bakeoff, rating_pack, scorers
from services.text_normalization import normalize_text

LINES = ("l01", "l03", "l25")  # neutral, neutral, serious
ENGINES = ("voxcpm2", "indicf5", "chatterbox-hi")


@pytest.fixture
def lingo_data(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path / "lingo")
    return tmp_path / "lingo"


def _wav(seconds: float = 0.5, rate: int = 48_000) -> bytes:
    t = np.arange(int(seconds * rate)) / rate
    buffer = io.BytesIO()
    sf.write(buffer, (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), rate, format="WAV", subtype="PCM_24")
    return buffer.getvalue()


async def _engine(form, files):
    return _wav(), {"X-Seed": form["seed"], "X-Audio-Duration": "0.5"}


def _run(engines=ENGINES, lines=LINES):
    run = bakeoff.create("v1", engines=engines, line_ids=lines)

    async def go():
        return [e async for e in bakeoff.generate(run, _engine, normalize_text, None)]

    asyncio.run(go())
    return run


def _reference(tmp_path):
    path = tmp_path / "reference.wav"
    path.write_bytes(_wav(1.0))
    return path


def _pack_data(folder) -> dict:
    html = (folder / "index.html").read_text(encoding="utf-8")
    return json.loads(re.search(r"const PACK = (\{.*?\});\n", html, re.S).group(1))


# ── Building the pack ────────────────────────────────────────────────────────

def test_pack_has_every_take_blind_and_16_bit(lingo_data, tmp_path):
    run = _run()
    folder = rating_pack.build(run, _reference(tmp_path))
    data = _pack_data(folder)
    key = rating_pack.load_key(run)
    assert data["pack_id"] == key["pack_id"] and len(key["takes"]) == 9
    assert [item["id"] for item in data["items"]] == list(LINES)
    assert {t for item in data["items"] for t in item["takes"]} == set(key["takes"])
    files = {p.name for p in (folder / "audio").iterdir()}
    assert files == {f"{t}.wav" for t in key["takes"]} | {"reference.wav"}
    assert sf.info(str(folder / "audio" / files.pop())).subtype == "PCM_16"
    # Blind: no engine name anywhere in the pack, and the key stays outside it.
    everything = (folder / "index.html").read_text(encoding="utf-8") + " ".join(files)
    for engine in ENGINES:
        assert engine not in everything.lower()
    assert not (folder / rating_pack.KEY_FILE).exists() and rating_pack.key_path(run).is_file()
    assert [e["id"] for e in data["emotions"]][0] == "neutral"


def test_lines_with_fewer_than_two_takes_are_left_out(lingo_data, tmp_path):
    run = _run()
    for engine in ("indicf5", "chatterbox-hi"):
        (bakeoff.take_dir(run, engine, "l03") / "audio.wav").unlink()
    data = _pack_data(rating_pack.build(run, _reference(tmp_path)))
    assert [item["id"] for item in data["items"]] == ["l01", "l25"]
    assert len(rating_pack.load_key(run)["takes"]) == 6


def test_a_new_pack_replaces_the_old_one(lingo_data, tmp_path):
    run = _run()
    first = rating_pack.load_key(run) if rating_pack.key_path(run).exists() else None
    assert first is None
    rating_pack.build(run, _reference(tmp_path))
    old = rating_pack.load_key(run)
    rating_pack.build(run, _reference(tmp_path))
    new = rating_pack.load_key(run)
    assert new["pack_id"] != old["pack_id"] and not set(new["takes"]) & set(old["takes"])
    assert len(list((rating_pack.pack_dir(run) / "audio").iterdir())) == 10


def test_nothing_to_compare_is_refused(lingo_data, tmp_path):
    run = _run(engines=("voxcpm2",))
    with pytest.raises(ValueError, match="two engines"):
        rating_pack.build(run, _reference(tmp_path))
    assert not rating_pack.pack_dir(run).exists()


def test_line_text_cannot_end_the_script_element():
    html = rating_pack._page({"items": [{"text": "</script><b>x"}]})
    assert "</script><b>" not in html.split("const PACK = ", 1)[1].split(";\n", 1)[0]


def test_page_script_is_valid_javascript(tmp_path):
    import shutil
    import subprocess

    runtime = shutil.which("node") or shutil.which("bun")
    if runtime is None:
        pytest.skip("no JavaScript runtime")
    html = rating_pack._page({"pack_id": "p", "seed": 1, "reference": "r", "items": [], "emotions": []})
    script = html.split("<script>", 1)[1].split("</script>", 1)[0]
    path = tmp_path / "page.js"
    path.write_text(script, encoding="utf-8")
    from pathlib import Path

    if Path(runtime).stem.lower() == "node":
        args = [runtime, "--check", str(path)]
    else:
        args = [runtime, "build", str(path), "--outdir", str(tmp_path / "out")]
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_page_works_in_a_real_browser(lingo_data, tmp_path):
    """Start, listen, rate, reload, other listener, save: in Edge or Chrome via Playwright."""
    import shutil
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    node = shutil.which("node")
    if node is None or not (root / "node_modules" / "playwright").is_dir():
        pytest.skip("needs node and the repository's Playwright")
    run = _run()
    folder = rating_pack.build(run, _reference(tmp_path))
    results = tmp_path / "results.json"
    done = subprocess.run([node, str(Path(__file__).with_name("rating_page_check.js")), str(root), str(folder),
                           str(results), str(len(LINES))], capture_output=True, text=True, timeout=180, check=False)
    if done.returncode == 3:
        pytest.skip("no browser for Playwright")
    assert done.returncode == 0, done.stdout + done.stderr
    checked = rating_pack.check_results(run, json.loads(results.read_text(encoding="utf-8")))
    assert checked["listener"] == 7 and len(checked["ratings"]) == 3


# ── Results ──────────────────────────────────────────────────────────────────

def _results(run, listener=1, pick=None, **extra) -> dict:
    """A results file rating every take; ``pick(engine, line)`` -> (natural, voice, emotion)."""
    key = rating_pack.load_key(run)
    lines = {line["id"]: line for line in bakeoff.line_set()["script"]["lines"]}
    pick = pick or (lambda engine, line: (4, 4, lines[line]["emotion"]))
    ratings = []
    for take, info in key["takes"].items():
        natural, voice, emotion = pick(info["engine"], info["line_id"])
        ratings.append({"item": info["line_id"], "take": take, "natural": natural, "voice": voice, "emotion": emotion})
    return {"format": "lingo-ratings", "version": 1, "pack_id": key["pack_id"], "listener": listener,
            "complete": True, "ratings": ratings, **extra}


@pytest.fixture
def packed(lingo_data, tmp_path):
    run = _run()
    rating_pack.build(run, _reference(tmp_path))
    return run


def test_good_results_are_kept_per_listener(packed):
    assert rating_pack.import_results(packed, _results(packed, 3)) == {"listener": 3, "ratings": 9, "complete": True}
    stored = json.loads((packed.folder / "ratings" / "listener-03.json").read_text(encoding="utf-8"))
    assert stored["listener"] == 3 and len(stored["ratings"]) == 9
    with pytest.raises(FileExistsError):
        rating_pack.import_results(packed, _results(packed, 3))
    rating_pack.import_results(packed, _results(packed, 3), replace=True)


@pytest.mark.parametrize("change, message", [
    (lambda r: r.update(format="other"), "not a Lingo ratings file"),
    (lambda r: r.update(pack_id="bo_x-000000"), "different listening pack"),
    (lambda r: r.update(listener=0), "listener number"),
    (lambda r: r.update(listener=True), "listener number"),
    (lambda r: r.update(ratings=[]), "no ratings"),
    (lambda r: r["ratings"][0].update(take="ffffffffffff"), "doesn't have"),
    (lambda r: r["ratings"][0].update(item="l99"), "doesn't have"),
    (lambda r: r["ratings"].append(dict(r["ratings"][0])), "repeats"),
    (lambda r: r["ratings"][0].update(natural=6), "1 to 5"),
    (lambda r: r["ratings"][0].update(voice="4"), "1 to 5"),
    (lambda r: r["ratings"][0].update(natural=True), "1 to 5"),
    (lambda r: r["ratings"][0].update(emotion="angry"), "unknown feeling"),
])
def test_bad_results_are_refused_with_the_reason(packed, change, message):
    results = _results(packed)
    change(results)
    with pytest.raises(rating_pack.InvalidResults, match=message):
        rating_pack.check_results(packed, results)


def test_cant_tell_is_a_valid_answer(packed):
    results = _results(packed, pick=lambda e, line: (3, 3, "unsure"))
    assert rating_pack.check_results(packed, results)["ratings"][0]["emotion"] == "unsure"


def test_results_need_a_pack(lingo_data):
    run = _run()
    with pytest.raises(rating_pack.InvalidResults, match="no rating pack"):
        rating_pack.check_results(run, {})


# ── Summing up ───────────────────────────────────────────────────────────────

def test_summary_means_feelings_and_a_clear_choice(packed):
    def listener_a(engine, line):
        return {"voxcpm2": (5, 3, "neutral"), "indicf5": (3, 4, "neutral"), "chatterbox-hi": (2, 5, "serious")}[engine]

    def listener_b(engine, line):
        return {"voxcpm2": (4, 3, "neutral"), "indicf5": (3, 4, "serious"), "chatterbox-hi": (2, 5, "serious")}[engine]

    rating_pack.import_results(packed, _results(packed, 1, listener_a))
    rating_pack.import_results(packed, _results(packed, 2, listener_b))
    summary = rating_pack.summarize(packed)
    vox = summary["overall"]["engines"]["voxcpm2"]
    assert summary["listeners"] == [1, 2] and vox["ratings"] == 6
    assert vox["natural"] == 4.5 and vox["voice"] == 3.0
    # l25 is serious, l01/l03 neutral: voxcpm2 always answered "neutral".
    assert vox["emotion_heard_pct"] == pytest.approx(66.7)
    assert summary["overall"]["choice"] == {"engine": "voxcpm2", "close": False, "runner_up": "indicf5"}
    assert summary["emotion_heard"]["chatterbox-hi"]["neutral"] == {"serious": 4}
    assert set(summary["by_emotion"]) == {"neutral", "serious"}


def test_a_small_difference_is_too_close_to_call(packed):
    def listener(number):
        def pick(engine, line):
            base = {"voxcpm2": 4, "indicf5": 4, "chatterbox-hi": 2}[engine]
            wobble = (number + LINES.index(line)) % 2  # 4 or 5, alternating
            return (base + (wobble if engine != "chatterbox-hi" else 0), 3, "neutral")
        return pick

    for number in (1, 2, 3):
        rating_pack.import_results(packed, _results(packed, number, listener(number)))
    choice = rating_pack.summarize(packed)["overall"]["choice"]
    assert choice["close"] is True and {choice["engine"], choice["runner_up"]} == {"voxcpm2", "indicf5"}


def test_ratings_of_an_older_pack_are_ignored(packed, tmp_path):
    rating_pack.import_results(packed, _results(packed, 1))
    rating_pack.build(packed, _reference(tmp_path))
    assert rating_pack.summarize(packed)["listeners"] == []


def test_recognised_means_named_more_than_any_other_feeling():
    assert bakeoff.recognised({"serious": 3, "neutral": 2}, "serious") is True
    assert bakeoff.recognised({"serious": 2, "neutral": 2}, "serious") is False
    assert bakeoff.recognised({"neutral": 2}, "serious") is False
    assert bakeoff.recognised({}, "serious") is None


def test_report_shows_the_listener_section(packed):
    report = bakeoff.report_markdown(bakeoff.summarize(packed))
    assert "No listener ratings yet" in report
    rating_pack.import_results(packed, _results(packed, 1, lambda e, line: (5 if e == "indicf5" else 3, 4, "neutral")))
    report = bakeoff.report_markdown(bakeoff.summarize(packed))
    assert "1 listeners (1 finished every line)" in report
    assert "| Naturalness (QR-1) | 3.00 | 5.00 ✓ | 3.00 |" in report
    assert "**Most natural overall:** IndicF5" in report
    assert re.search(r"\| serious \| [^|]+not recognised[^|]*\|", report)
    assert "| neutral | 3.00 · recognised | 5.00 · recognised | 3.00 · recognised |" in report


# ── HTTP ─────────────────────────────────────────────────────────────────────

@pytest.fixture
def app_db(tmp_path, monkeypatch):
    import core.config

    path = str(tmp_path / "omnivoice.db")
    monkeypatch.setattr(core_db, "DB_PATH", path)
    voices = tmp_path / "voices"
    voices.mkdir()
    (voices / "v1.wav").write_bytes(_wav(1.0))
    monkeypatch.setattr(core.config, "VOICES_DIR", str(voices))
    with sqlite3.connect(path) as conn:
        conn.executescript(core_db._BASE_SCHEMA)
        conn.execute("INSERT INTO voice_profiles (id, name, ref_audio_path) VALUES ('v1', 'hindi', 'v1.wav')")


def _app(monkeypatch) -> FastAPI:
    from api.routers import lingo as lingo_router

    monkeypatch.setattr(scorers, "status", lambda: {"ready": True})
    app = FastAPI()
    app.include_router(lingo_router.router)

    @app.post("/generate")
    async def fake_generate(seed: str = Form(...)):
        return Response(_wav(), media_type="audio/wav", headers={"X-Seed": seed})

    return app


def test_http_pack_and_ratings(lingo_data, app_db, monkeypatch):
    run = _run()
    with TestClient(_app(monkeypatch), client=("127.0.0.1", 5000)) as client:
        res = client.post(f"/lingo/eval/bakeoff/{run.run_id}/pack")
        assert res.status_code == 200, res.text
        assert res.json()["takes"] == 9 and (rating_pack.pack_dir(run) / "index.html").is_file()
        imported = client.post(f"/lingo/eval/bakeoff/{run.run_id}/ratings", json=_results(run, 2))
        assert imported.status_code == 200 and imported.json()["ratings"] == 9
        assert "Listener ratings" in (run.folder / "report.md").read_text(encoding="utf-8")
        assert client.post(f"/lingo/eval/bakeoff/{run.run_id}/ratings", json=_results(run, 2)).status_code == 409
        replaced = client.post(f"/lingo/eval/bakeoff/{run.run_id}/ratings?replace=true", json=_results(run, 2))
        assert replaced.status_code == 200
        bad = client.post(f"/lingo/eval/bakeoff/{run.run_id}/ratings", json={"format": "x"})
        assert bad.status_code == 422 and "not a Lingo ratings file" in bad.json()["detail"]
        summary = client.get(f"/lingo/eval/bakeoff/{run.run_id}").json()
        assert summary["listening"]["listeners"] == [2]
        assert client.post("/lingo/eval/bakeoff/bo_20000101_000000/pack").status_code == 404


def test_http_pack_needs_two_engines(lingo_data, app_db, monkeypatch):
    run = _run(engines=("voxcpm2",))
    with TestClient(_app(monkeypatch), client=("127.0.0.1", 5000)) as client:
        assert client.post(f"/lingo/eval/bakeoff/{run.run_id}/pack").status_code == 409
