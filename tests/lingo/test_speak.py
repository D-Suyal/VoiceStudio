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


def test_the_directed_text_is_spoken_in_one_take_with_the_screens_settings():
    fields = {"text": "typed", "profile_id": "voice_1", "engine": "voxcpm2", "seed": "77", "stream": "true",
              "paragraph_gap_ms": "500", "emotion": "happy"}
    form = speak.one_take_form(DOCUMENT, fields, "voxcpm2")
    # As if the punctuation had been typed: one text, a paragraph break at the long pause.
    assert form["text"] == "वाह, सही जवाब! अब अगला सवाल।\n\nध्यान से सुनिए।"
    assert form["profile_id"] == "voice_1" and form["seed"] == "77" and form["paragraph_gap_ms"] == "500"
    assert form["emotion"] == "happy"  # the screen's own settings are kept
    assert "stream" not in form  # a directed take comes back whole


def test_an_engine_that_reads_only_indian_scripts_gets_devanagari():
    document = {"lines": [{"text": "आज हम Python सीखेंगे।", "pause_after_ms": 0}]}
    assert "Python" not in speak.one_take_form(document, {}, "indicf5")["text"]
    assert speak.one_take_form(document, {}, "omnivoice")["text"] == "आज हम Python सीखेंगे।"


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

def _app(monkeypatch, *, running=True, model_present=True, llm=None):
    from api.routers import lingo as lingo_router

    monkeypatch.setattr(ollama_service, "status", lambda: {
        "running": running, "model_present": model_present, "model": "qwen3:8b", "installed": True,
        "local": True, "url": "http://127.0.0.1:11434"})
    monkeypatch.setattr(director, "Ollama", lambda model=None: llm or FakeLLM(
        [("वाह, सही जवाब!", "excited", 2)], [("अब अगला सवाल।", "neutral", 2)]))
    app = FastAPI()
    app.include_router(lingo_router.router)
    seen = []

    @app.post("/generate")
    async def fake_generate(text: str = Form(...), seed: str = Form(None), profile_id: str = Form(None),
                            paragraph_gap_ms: str = Form(None), stream: str = Form(None)):
        seen.append({"text": text, "seed": seed, "profile_id": profile_id, "paragraph_gap_ms": paragraph_gap_ms,
                     "stream": stream})
        return Response(b"RIFFtake", media_type="audio/wav", headers={
            "X-Audio-Id": "take1", "X-Seed": seed or "1", "X-Audio-Duration": "2.5", "Server": "fake"})

    app.state.seen = seen
    return app


def test_speak_says_the_directed_text_in_one_take(monkeypatch):
    app = _app(monkeypatch)
    with TestClient(app, client=("127.0.0.1", 5000)) as client:
        res = client.post("/lingo/tts/speak", data={
            "text": "वाह सही जवाब\n\nअब अगला सवाल", "profile_id": "voice_1", "engine": "voxcpm2",
            "seed": "5", "paragraph_gap_ms": "600", "stream": "true", "language": "Hindi"})
    assert res.status_code == 200, res.text
    # /generate's own take, answered as it answered.
    assert res.content == b"RIFFtake" and res.headers["X-Audio-Id"] == "take1"
    assert res.headers["X-Seed"] == "5" and res.headers["X-Audio-Duration"] == "2.5"
    assert "fake" not in res.headers.get("server", "")
    direction = json.loads(base64.b64decode(res.headers["X-Lingo-Direction"]))
    assert [(line["text"], line["emotion"]) for line in direction["lines"]] == [
        ("वाह, सही जवाब!", "excited"), ("अब अगला सवाल।", "neutral")]
    # One take, punctuated as a person would type it, with the screen's own settings.
    assert app.state.seen == [{"text": "वाह, सही जवाब!\n\nअब अगला सवाल।", "seed": "5", "profile_id": "voice_1",
                               "paragraph_gap_ms": "600", "stream": None}]


@pytest.mark.parametrize(("running", "model_present", "code"), [
    (False, False, "ollama_offline"), (True, False, "ollama_model_missing")])
def test_speak_without_the_model_says_what_to_do(monkeypatch, running, model_present, code):
    app = _app(monkeypatch, running=running, model_present=model_present)
    with TestClient(app, client=("127.0.0.1", 5000)) as client:
        res = client.post("/lingo/tts/speak", data={"text": "वाह सही जवाब"})
    assert res.status_code == 503 and res.json()["detail"]["code"] == code
    assert app.state.seen == []  # nothing was rendered


def test_speak_when_ollama_stops_mid_direction_asks_to_start_it(monkeypatch):
    app = _app(monkeypatch, llm=FakeLLM(director.ModelUnreachable("gone")))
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
