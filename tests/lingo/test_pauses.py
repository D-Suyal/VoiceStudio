"""Stray pauses: silences the text doesn't call for shrink; its own pauses stay."""

from __future__ import annotations

import io

import numpy as np
import pytest
import soundfile as sf
from fastapi import FastAPI, Form
from fastapi.responses import Response
from fastapi.testclient import TestClient

from lingo.tts import director, ollama_service, pauses, style

RATE = 24_000
TEXT = "so we learned, that in programming an instruction means a command."


def _take(gaps: dict[str, float], text: str = TEXT, word_gap: float = 0.04):
    """Speech whose words last as long as their syllables, with ``gaps`` after some words."""
    rng = np.random.default_rng(0)
    parts = [np.zeros(int(0.1 * RATE), dtype=np.float32)]
    for word in text.replace(",", "").replace(".", "").split():
        n = int(style.syllables(word) * 0.2 * RATE)
        parts.append((0.3 * np.sin(np.arange(n) * 2 * np.pi * 220 / RATE)).astype(np.float32))
        parts.append(np.zeros(int(gaps.get(word, word_gap) * RATE), dtype=np.float32))
    audio = np.concatenate(parts + [np.zeros(int(0.1 * RATE), dtype=np.float32)])
    return audio + rng.normal(0, 1e-4, audio.size).astype(np.float32)  # room tone


def _silences(audio):
    mask = style.speech_mask(audio, RATE, bridge_s=0.0)
    on = np.flatnonzero(mask)
    return [round((b - a - 1) * style._FRAME_S, 2) for a, b in zip(on[:-1], on[1:]) if b - a > 1]


def test_a_pause_at_punctuation_stays_and_one_mid_phrase_shrinks():
    audio = _take({"learned": 0.30, "instruction": 0.30})
    found = pauses.strays(audio, RATE, TEXT)
    assert len(found) == 1
    # The stray one follows "instruction", well past the comma.
    assert found[0].start_s > len(audio) / RATE / 2 and found[0].length_s == pytest.approx(0.30, abs=0.03)

    tidied, again = pauses.tidy(audio, RATE, TEXT)
    assert again == found
    assert (len(audio) - len(tidied)) / RATE == pytest.approx(0.30 - pauses.KEEP_S, abs=0.03)
    gaps = _silences(tidied)
    assert max(gaps) == pytest.approx(0.30, abs=0.03)  # the comma's pause, untouched
    assert sorted(gaps)[-2] < pauses.STRAY_MIN_S


def test_gaps_between_words_are_left_alone():
    audio = _take({})
    assert pauses.strays(audio, RATE, TEXT) == []
    tidied, _ = pauses.tidy(audio, RATE, TEXT)
    assert np.array_equal(tidied, audio)


def test_without_punctuation_every_long_silence_is_stray():
    text = TEXT.replace(",", "").replace(".", "")
    audio = _take({"learned": 0.30, "instruction": 0.25}, text)
    assert [round(s.length_s, 1) for s in pauses.strays(audio, RATE, text)] == [0.3, 0.2]


def test_a_paragraph_break_counts_as_a_pause():
    text = "so we learned\n\nthat in programming an instruction means a command"
    audio = _take({"learned": 0.60}, text)
    assert pauses.strays(audio, RATE, text) == []


def test_the_cut_is_smooth():
    audio = _take({"instruction": 0.30})
    tidied, found = pauses.tidy(audio, RATE, TEXT)
    assert found
    assert np.max(np.abs(np.diff(tidied))) <= np.max(np.abs(np.diff(audio))) + 1e-3


# --- /lingo/tts/speak saves the tidied take over the one /generate kept ---


def _wav(audio) -> bytes:
    out = io.BytesIO()
    sf.write(out, audio, RATE, subtype="PCM_16", format="WAV")
    return out.getvalue()


@pytest.fixture
def app(monkeypatch, tmp_path):
    import contextlib

    from api.routers import lingo as lingo_router
    from core import config, db
    from test_director import FakeLLM  # tests/lingo is on sys.path

    monkeypatch.setattr(ollama_service, "status", lambda: {
        "running": True, "model_present": True, "model": "qwen3:8b", "installed": True,
        "local": True, "url": "http://127.0.0.1:11434"})
    monkeypatch.setattr(director, "Ollama", lambda model=None: FakeLLM(
        [("so we learned, that in programming an instruction means a command.", "explaining", 2)]))
    monkeypatch.setattr(config, "OUTPUTS_DIR", str(tmp_path))
    updates = []

    class _Conn:
        def execute(self, sql, args):
            updates.append((sql, args))

    monkeypatch.setattr(db, "db_conn", lambda: contextlib.nullcontext(_Conn()))
    wav = _wav(_take({"learned": 0.30, "instruction": 0.30}))
    app = FastAPI()
    app.include_router(lingo_router.router)

    @app.post("/generate")
    async def fake_generate(text: str = Form(...)):
        (tmp_path / "take1.wav").write_bytes(wav)
        return Response(wav, media_type="audio/wav", headers={
            "X-Audio-Id": "take1", "X-Audio-Path": "take1.wav", "X-Audio-Duration": "9.99"})

    app.state.original, app.state.updates, app.state.saved = wav, updates, tmp_path / "take1.wav"
    return app


def _speak(app):
    with TestClient(app, client=("127.0.0.1", 5000)) as client:
        res = client.post("/lingo/tts/speak", data={"text": "so we learned that in programming an instruction "
                                                            "means a command", "engine": "omnivoice"})
    assert res.status_code == 200, res.text
    return res


def test_speak_answers_and_keeps_the_take_without_its_stray_pause(app):
    res = _speak(app)
    original, _ = sf.read(io.BytesIO(app.state.original), dtype="float32")
    played, rate = sf.read(io.BytesIO(res.content), dtype="float32")
    assert rate == RATE and len(original) - len(played) > 0.2 * RATE
    assert app.state.saved.read_bytes() == res.content  # history plays what was answered
    assert sf.info(app.state.saved).subtype == "PCM_16"
    duration = round(len(played) / RATE, 2)
    assert res.headers["X-Audio-Duration"] == str(duration) and res.headers["X-Audio-Id"] == "take1"
    assert app.state.updates == [(
        "UPDATE generation_history SET duration_seconds = ? WHERE audio_path = ?", (duration, "take1.wav"))]


def test_a_take_that_cannot_be_saved_over_comes_back_as_it_was(app, monkeypatch):
    import os

    def refuse(src, dst):
        raise PermissionError("in use")

    monkeypatch.setattr(os, "replace", refuse)
    res = _speak(app)
    assert res.content == app.state.original == app.state.saved.read_bytes()
    assert res.headers["X-Audio-Duration"] == "9.99" and app.state.updates == []
    assert not list(app.state.saved.parent.glob("*.tidy"))
