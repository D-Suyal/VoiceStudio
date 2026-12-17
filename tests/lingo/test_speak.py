"""The clone screen's directed takes (lingo.tts.speak, /lingo/tts/speak) and starting Ollama."""

from __future__ import annotations

import asyncio
import base64
import io
import json

import numpy as np
import pytest
import soundfile as sf
from fastapi import FastAPI, Form, Response
from fastapi.testclient import TestClient

from lingo.tts import director, ollama_service, speak

from test_director import FakeLLM  # noqa: E402  (tests/lingo is on sys.path)

RATE = 48000


def _wav(seconds: float) -> bytes:
    t = np.arange(int(seconds * RATE)) / RATE
    speech = (t > 0.1 * seconds) & (t < 0.9 * seconds)
    audio = 0.3 * np.sin(2 * np.pi * 180 * t) * speech + 0.001 * np.random.default_rng(1).standard_normal(len(t))
    buffer = io.BytesIO()
    sf.write(buffer, audio.astype(np.float32), RATE, format="WAV")
    return buffer.getvalue()


DOCUMENT = {"id": "scr_0090", "kind": "lesson", "language": "hi-en", "numbers": "hi", "title": "",
            "direction": {"source": "llm:fake", "paragraphs": ["llm:fake"], "warnings": []},
            "lines": [
                {"id": "l001", "text": "वाह, सही जवाब!", "emotion": "excited", "intensity": 2, "pause_after_ms": 350},
                {"id": "l002", "text": "अब अगला सवाल।", "emotion": "neutral", "intensity": 2, "pause_after_ms": 700},
                {"id": "l003", "text": "ध्यान से सुनिए।", "emotion": "serious", "intensity": 3, "pause_after_ms": 0},
            ]}


def test_each_engine_gets_the_emotion_its_own_way():
    assert speak.emotion_fields("voxcpm2", "excited", 2) == {"emotion": "excited, energetic"}
    assert speak.emotion_fields("voxcpm2", "serious", 3) == {"emotion": "very serious, emphatic"}
    # Neutral still gets a direction, so every line uses the voice alike.
    assert speak.emotion_fields("voxcpm2", "neutral", 2) == {"emotion": "natural, steady voice"}
    # Any other engine that reads a written emotion gets the same words.
    assert speak.emotion_fields("indextts2", "praising", 2) == {"emotion": "happy, praising"}
    assert speak.emotion_fields(None, "praising", 2) == {"emotion": "happy, praising"}
    chatterbox = speak.emotion_fields("chatterbox-hi", "excited", 2)
    assert chatterbox["emotion"] == "excited" and float(chatterbox["emo_alpha"]) > 0


def test_every_line_keeps_the_screens_voice_and_one_seed():
    calls = []

    async def synthesize(form, uploads):
        calls.append((form, uploads))
        return _wav(0.5), {"X-Audio-Id": f"take{len(calls)}"}

    fields = {"text": "ignored", "profile_id": "voice_1", "engine": "voxcpm2", "num_step": "10",
              "emo_text": "happy", "duration": "12", "seed": "77", "paragraph_gap_ms": "500"}
    uploads = {"ref_audio": ("clip.wav", b"RIFF", "audio/wav")}
    ids: list[str] = []
    take = asyncio.run(speak.render(DOCUMENT, fields, uploads, synthesize, take_ids=ids))
    assert [form["text"] for form, _ in calls] == [line["text"] for line in DOCUMENT["lines"]]
    assert {form["seed"] for form, _ in calls} == {"77"} and take.seed == 77
    assert all(form["profile_id"] == "voice_1" and form["num_step"] == "10" for form, _ in calls)
    assert all(u is uploads for _, u in calls)  # the same clip on every line
    # The screen's own emotion, whole-take duration and paragraph gap don't reach a line.
    assert not any(key in form for form, _ in calls for key in ("emo_text", "duration", "paragraph_gap_ms"))
    assert [form["emotion"] for form, _ in calls] == ["excited, energetic", "natural, steady voice",
                                                     "very serious, emphatic"]
    assert ids == ["take1", "take2", "take3"] and take.line_take_ids is ids
    assert len(take.audio) == pytest.approx(RATE * (0.5 * 3 + 0.35 + 0.7), abs=2)
    assert take.text == "वाह, सही जवाब! अब अगला सवाल।\n\nध्यान से सुनिए।"


def test_a_line_that_fails_still_leaves_the_earlier_takes_to_clean_up():
    async def synthesize(form, uploads):
        if form["text"].startswith("अब"):
            raise RuntimeError("engine crashed")
        return _wav(0.3), {"x-audio-id": "first"}

    ids: list[str] = []
    with pytest.raises(RuntimeError, match="engine crashed"):
        asyncio.run(speak.render(DOCUMENT, {}, {}, synthesize, take_ids=ids))
    assert ids == ["first"]


def test_strict_direction_never_falls_back_to_rules():
    down = FakeLLM(director.ModelUnreachable("down"))
    with pytest.raises(director.ModelUnreachable):
        director.script("शाबाश बहुत बढ़िया", down, strict=True)
    # Not strict (the eval tool, the Lingo scripts): the rules take over.
    assert director.script("शाबाश बहुत बढ़िया", FakeLLM(director.ModelUnreachable("down")))[
        "direction"]["source"] == "rules"


# ── Starting Ollama ────────────────────────────────────────────────────────

def test_status_reads_ollamas_models(monkeypatch):
    monkeypatch.setattr(ollama_service, "_installed_models", lambda base: ["qwen3:8b", "llama3:latest"])
    found = ollama_service.status()
    assert found["running"] and found["model_present"] and found["local"]
    monkeypatch.setenv("LINGO_LLM_MODEL", "llama3")
    assert ollama_service.status()["model_present"]  # bare name means :latest
    monkeypatch.setattr(ollama_service, "_installed_models", lambda base: None)
    monkeypatch.setattr(ollama_service, "executable", lambda: None)
    assert ollama_service.status() == {**found, "running": False, "model_present": False,
                                       "installed": False, "model": "llama3"}


def test_start_runs_ollama_serve_and_waits_until_it_answers(monkeypatch):
    answers = iter([None, None, None, ["qwen3:8b"]])
    monkeypatch.setattr(ollama_service, "_installed_models", lambda base: next(answers))
    monkeypatch.setattr(ollama_service, "executable", lambda: "/opt/ollama")
    monkeypatch.setattr(ollama_service.time, "sleep", lambda s: None)
    started = []
    monkeypatch.setattr(ollama_service.subprocess, "Popen", lambda args, **kw: started.append((args, kw)))
    found = ollama_service.start()
    assert found["running"] and started[0][0] == ["/opt/ollama", "serve"]
    assert started[0][1]["stdout"] is ollama_service.subprocess.DEVNULL


def test_start_refuses_what_it_cannot_start(monkeypatch):
    monkeypatch.setattr(ollama_service, "_installed_models", lambda base: None)
    monkeypatch.setattr(ollama_service, "executable", lambda: None)
    with pytest.raises(ollama_service.NotInstalled, match="ollama.com"):
        ollama_service.start()
    monkeypatch.setenv("LINGO_LLM_URL", "http://10.0.0.5:11434")
    with pytest.raises(ollama_service.CannotStart, match="isn't on this computer"):
        ollama_service.start()


def test_a_running_ollama_is_not_started_again(monkeypatch):
    monkeypatch.setattr(ollama_service, "_installed_models", lambda base: ["qwen3:8b"])
    monkeypatch.setattr(ollama_service.subprocess, "Popen", lambda *a, **k: pytest.fail("started twice"))
    assert ollama_service.start()["running"]


# ── HTTP ───────────────────────────────────────────────────────────────────

def _app(monkeypatch, *, running=True, model_present=True, llm=None, finalized=None, forgotten=None):
    from api.routers import generation
    from api.routers import lingo as lingo_router
    from api.routers.lingo import tts as tts_router

    monkeypatch.setattr(ollama_service, "status", lambda: {
        "running": running, "model_present": model_present, "model": "qwen3:8b", "installed": True,
        "local": True, "url": "http://127.0.0.1:11434"})
    monkeypatch.setattr(director, "Ollama", lambda model=None: llm or FakeLLM(
        [("वाह, सही जवाब!", "excited", 2)], [("अब अगला सवाल।", "neutral", 2)]))

    async def finalize(audio, rate, **kw):
        finalized.append({"samples": audio.shape[-1], "rate": rate, **kw})
        return audio, {"id": "passage1", "filename": "passage1.wav", "duration": 1.0, "gen_time": 2.0,
                       "_wav_bytes": b"RIFFpassage"}

    monkeypatch.setattr(generation, "_finalize_generation", finalize)
    monkeypatch.setattr(tts_router, "_forget_line_takes", lambda ids: forgotten.append(list(ids)))
    app = FastAPI()
    app.include_router(lingo_router.router)
    seen = []

    @app.post("/generate")
    async def fake_generate(text: str = Form(...), seed: str = Form(...), emotion: str = Form(None),
                            profile_id: str = Form(None)):
        seen.append({"text": text, "seed": seed, "emotion": emotion, "profile_id": profile_id})
        return Response(_wav(0.4), media_type="audio/wav", headers={"X-Audio-Id": f"line{len(seen)}"})

    app.state.seen = seen
    return app


def test_speak_returns_one_take_with_its_direction(monkeypatch):
    finalized, forgotten = [], []
    app = _app(monkeypatch, finalized=finalized, forgotten=forgotten)
    with TestClient(app, client=("127.0.0.1", 5000)) as client:
        res = client.post("/lingo/tts/speak", data={
            "text": "वाह सही जवाब\n\nअब अगला सवाल", "profile_id": "voice_1", "engine": "voxcpm2",
            "seed": "5", "wav_bits": "24", "language": "Hindi"})
    assert res.status_code == 200, res.text
    assert res.content == b"RIFFpassage" and res.headers["X-Audio-Id"] == "passage1"
    assert res.headers["X-Seed"] == "5"
    direction = json.loads(base64.b64decode(res.headers["X-Lingo-Direction"]))
    assert [(line["text"], line["emotion"]) for line in direction["lines"]] == [
        ("वाह, सही जवाब!", "excited"), ("अब अगला सवाल।", "neutral")]
    assert [s["emotion"] for s in app.state.seen] == ["excited, energetic", "natural, steady voice"]
    assert {s["profile_id"] for s in app.state.seen} == {"voice_1"}
    [saved] = finalized
    assert saved["history_mode"] == "clone" and saved["already_marked"] and saved["wav_bits"] == 24
    assert saved["text"] == "वाह, सही जवाब!\n\nअब अगला सवाल।" and saved["used_seed"] == 5
    assert saved["samples"] == pytest.approx(RATE * (0.4 + 0.7 + 0.4), abs=2)
    assert forgotten == [["line1", "line2"]]  # the per-line takes leave history


@pytest.mark.parametrize(("running", "model_present", "code"), [
    (False, False, "ollama_offline"), (True, False, "ollama_model_missing")])
def test_speak_without_the_model_says_what_to_do(monkeypatch, running, model_present, code):
    app = _app(monkeypatch, running=running, model_present=model_present, finalized=[], forgotten=[])
    with TestClient(app, client=("127.0.0.1", 5000)) as client:
        res = client.post("/lingo/tts/speak", data={"text": "वाह सही जवाब"})
    assert res.status_code == 503 and res.json()["detail"]["code"] == code
    assert app.state.seen == []  # nothing was rendered


def test_speak_when_ollama_stops_mid_direction_asks_to_start_it(monkeypatch):
    app = _app(monkeypatch, llm=FakeLLM(director.ModelUnreachable("gone")), finalized=[], forgotten=[])
    with TestClient(app, client=("127.0.0.1", 5000)) as client:
        res = client.post("/lingo/tts/speak", data={"text": "वाह सही जवाब"})
    assert res.status_code == 503 and res.json()["detail"]["code"] == "ollama_offline"


def test_director_start_route_reports_why_it_cannot(monkeypatch):
    from api.routers import lingo as lingo_router

    def not_installed():
        raise ollama_service.NotInstalled("Ollama isn't installed.")

    monkeypatch.setattr(ollama_service, "start", not_installed)
    app = FastAPI()
    app.include_router(lingo_router.router)
    with TestClient(app, client=("127.0.0.1", 5000)) as client:
        res = client.post("/lingo/tts/director/start")
        assert res.status_code == 404 and res.json()["detail"]["code"] == "ollama_not_installed"
        monkeypatch.setattr(ollama_service, "status", lambda: {"running": True})
        assert client.get("/lingo/tts/director/status").json() == {"running": True}
