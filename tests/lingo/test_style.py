"""Reference feel (lingo.tts.style, /lingo/tts/styles): one recording's voice and delivery."""

from __future__ import annotations

import asyncio
import base64
import io
import json

import numpy as np
import pytest
import soundfile as sf
from fastapi import FastAPI, File, Form, Response, UploadFile
from fastapi.testclient import TestClient

from lingo.core import paths
from lingo.tts import director, ollama_service, style

from test_director import FakeLLM  # noqa: E402  (tests/lingo is on sys.path)

RATE = 24000


def _speech(spans: list[tuple[float, float]], total: float, rate: int = RATE) -> np.ndarray:
    """Tone bursts (speech) at ``spans``, faint noise elsewhere."""
    t = np.arange(int(total * rate)) / rate
    audio = 0.0005 * np.random.default_rng(3).standard_normal(len(t))
    for start, end in spans:
        on = (t >= start) & (t < end)
        audio[on] += 0.3 * np.sin(2 * np.pi * 200 * t[on])
    return audio.astype(np.float32)


def _wav(seconds: float, rate: int = RATE) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, _speech([(0.05, seconds - 0.05)], seconds, rate), rate, format="WAV")
    return buffer.getvalue()


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path / "lingo")
    return tmp_path / "lingo"


# ── Measuring speech ────────────────────────────────────────────────────────

def test_syllables_are_counted_as_spoken_in_either_script():
    # Hindi drops the inherent "a" at a word's end and between a vowel and a consonant-vowel.
    assert [style.syllables(w) for w in ("अब", "अगला", "सवाल", "बराबर", "समझना", "नमस्ते", "आप")] == [
        1, 2, 2, 3, 3, 2, 1]
    assert style.syllables("बढ़िया") == 3 and style.syllables("हाँ") == 1
    # The same word in either script counts alike, so clip and line share one scale.
    assert style.syllables("कमांड") == style.syllables("command") == 2
    assert style.syllables("प्रोग्रामिंग") == style.syllables("programming") == 3
    assert style.syllables("Python") == 2 and style.syllables("computer") == 3
    assert style.syllables("chalo code") == 3  # silent final e
    assert style.syllables("") == 0 and style.syllables("।") == 0


def test_silences_and_pace_come_from_the_speech_itself():
    audio = _speech([(0.2, 1.2), (1.7, 2.7), (2.9, 3.9)], 4.2)
    gaps = style.silences(audio, RATE)
    assert [(round(a, 1), round(b, 1)) for a, b in gaps] == [(1.2, 1.7), (2.7, 2.9)]
    assert style.speech_seconds(audio, RATE) == pytest.approx(3.0, abs=0.1)
    assert style.pace("नमस्ते आप कैसे हैं", audio, RATE) == pytest.approx(6 / 3.0, rel=0.05)
    assert style.pace("हाँ", audio, RATE) is None  # too little to tell


# ── Analysing a reference ───────────────────────────────────────────────────

SEGMENTS = [style.Segment(0.2, 3.0, "पहला वाक्य है।"), style.Segment(3.5, 6.0, "दूसरा वाक्य है।"),
            style.Segment(6.4, 9.0, "तीसरा वाक्य है।"), style.Segment(10.6, 14.0, "चौथा वाक्य है।"),
            style.Segment(14.3, 15.0, "बस।")]
GAPS = [(3.0, 3.5), (6.0, 6.4), (9.0, 10.6), (12.0, 12.3), (14.0, 14.3)]


def test_clips_group_segments_and_cut_in_the_silence_after_them():
    clips = style.plan_clips(SEGMENTS, GAPS, 15.2)
    # 0.2–9.0 reaches the 8 s target; the long 1.6 s break also ends a clip.
    assert [c["id"] for c in clips] == ["c01", "c02"]
    first, second = clips
    assert first["text"] == "पहला वाक्य है। दूसरा वाक्य है। तीसरा वाक्य है।"
    assert first["start"] == pytest.approx(0.08) and first["end"] == pytest.approx(9.8)  # mid-silence
    assert second["start"] == pytest.approx(10.48) and second["text"].endswith("बस।")
    assert first["ends_sentence"]


def test_a_clip_too_short_to_clone_from_is_left_out_unless_it_is_all_there_is():
    short = [style.Segment(0.0, 1.0, "हाँ।"), style.Segment(3.0, 9.0, "यह एक लंबा वाक्य है।")]
    assert [c["text"] for c in style.plan_clips(short, [(1.0, 3.0)], 9.2)] == ["यह एक लंबा वाक्य है।"]
    only = style.plan_clips([style.Segment(0.0, 2.0, "हाँ जी।")], [], 2.1)
    assert [c["id"] for c in only] == ["c01"]


def test_pauses_between_sentences_and_inside_them_are_told_apart():
    found = style.pause_profile(SEGMENTS, GAPS)
    # Segment boundaries: 500, 400, 1600, 300 ms; the 300 ms silence at 12 s is inside a segment.
    assert found["samples"] == {"sentence": 4, "clause": 1}
    assert found["sentence_ms"] == 450
    assert found["clause_ms"] == 200  # one sample is too few: the default
    assert found["paragraph_ms"] == 1350 and found["topic_ms"] == 1755  # held to 3x a sentence pause
    sparse = style.pause_profile(SEGMENTS[:1], [])
    assert sparse["sentence_ms"] == director.PAUSES["sentence"]


def test_pauses_are_held_to_sane_ranges():
    long = [style.Segment(i * 10.0, i * 10.0 + 4, "हाँ।") for i in range(4)]
    gaps = [(i * 10.0 + 4, i * 10.0 + 10) for i in range(3)]
    assert style.pause_profile(long, gaps)["sentence_ms"] == style.PAUSE_LIMITS["sentence"][1]


def _style(**clips) -> dict:
    found = [{"id": cid, "emotion": emotion, "pace": p, "start": 0.0, "end": 8.0, "text": f"{cid} text"}
             for cid, (emotion, p) in clips.items()]
    by_emotion, anchor = style.choose(found)
    return {"id": "sty_0000abcd", "clips": found, "by_emotion": by_emotion, "anchor": anchor,
            "pauses": {"sentence_ms": 480, "paragraph_ms": 1100, "topic_ms": 1400, "clause_ms": 250}}


def test_each_emotion_has_one_clip_and_missing_ones_use_the_nearest():
    found = _style(c01=("explaining", 5.0), c02=("explaining", 6.5), c03=("praising", 5.1),
                   c04=("questioning", 4.0))
    assert found["by_emotion"] == {"explaining": "c01", "praising": "c03", "questioning": "c04"}
    assert found["anchor"] == "c01"  # calm and the most typical pace
    assert style.clip_for(found, "praising")["id"] == "c03"
    assert style.clip_for(found, "excited")["id"] == "c03"  # nearest: praising
    assert style.clip_for(found, "serious")["id"] == "c01"  # nearest: explaining
    only = _style(c01=("excited", 5.0))
    assert style.clip_for(only, "empathetic")["id"] == "c01"  # nothing near: the anchor


def test_a_line_is_stretched_to_its_clips_pace_only_when_it_is_off():
    assert style.tempo_for(5.0, 5.2) == 1.0  # within tolerance
    assert style.tempo_for(5.0, 6.5) == pytest.approx(0.769, abs=0.001)  # too fast: slowed
    assert style.tempo_for(5.0, 9.0) == style.TEMPO_MIN
    assert style.tempo_for(5.0, 3.0) == style.TEMPO_MAX
    assert style.tempo_for(None, 6.0) == 1.0


def test_the_directors_pauses_become_the_speakers_own():
    found = _style(c01=("neutral", 5.0))
    assert [style.style_pause(found, ms) for ms in (350, 700, 900, 0, None)] == [480, 1100, 1400, 0, 480]


def test_analyse_labels_every_clip_and_warns_about_a_muffled_recording():
    audio = _speech([(s.start, s.end) for s in SEGMENTS], 15.2)
    transcript = {"language": "hi", "segments": [{"start": s.start, "end": s.end, "text": s.text}
                                                 for s in SEGMENTS]}
    llm = FakeLLM([("पहला वाक्य है।", "explaining", 2), ("दूसरा वाक्य है।", "explaining", 2),
                   ("तीसरा वाक्य है।", "praising", 2)],
                  [("चौथा वाक्य है।", "praising", 3), ("बस।", "neutral", 1)])
    found = style.analyse(audio, RATE, transcript, llm, name="Suyal", source_rate=16000)
    assert [(c["id"], c["emotion"], c["intensity"]) for c in found["clips"]] == [
        ("c01", "explaining", 2), ("c02", "praising", 3)]
    assert found["by_emotion"] == {"explaining": "c01", "praising": "c02"} and found["anchor"] == "c01"
    assert all(c["pace"] for c in found["clips"]) and found["pace"]
    codes = [w["code"] for w in found["warnings"]]
    assert codes == ["low_sample_rate", "emotions_missing"]
    with pytest.raises(style.InvalidStyle, match="No speech"):
        style.analyse(audio, RATE, {"segments": []}, llm, name="x", source_rate=RATE)


def test_a_style_is_stored_listed_and_deleted(data_dir):
    audio = _speech([(0.2, 9.0)], 10.0)
    found = {"name": "Suyal", "clips": [{"id": "c01", "start": 0.1, "end": 9.4, "text": "t", "emotion": "neutral",
                                         "intensity": 2, "pace": 5.0, "duration_s": 9.3}],
             "by_emotion": {"neutral": "c01"}, "anchor": "c01", "pauses": {}, "warnings": []}
    stored = style.save("sty_0000abcd", found, audio, RATE)
    assert style.load("sty_0000abcd") == stored
    assert sf.info(style.clip_path("sty_0000abcd", "c01")).duration == pytest.approx(9.3, abs=0.01)
    assert [s["id"] for s in style.listing()] == ["sty_0000abcd"]
    assert style.delete("sty_0000abcd") and not style.delete("sty_0000abcd")
    with pytest.raises(style.InvalidStyle):
        style.style_dir("../escape")
    with pytest.raises(style.InvalidStyle):
        style.clip_path("sty_0000abcd", "../../x")


def test_decode_refuses_a_reference_too_short_to_learn_from(tmp_path):
    short = tmp_path / "short.wav"
    sf.write(short, _speech([(0.1, 2.0)], 3.0), RATE)
    with pytest.raises(style.InvalidStyle, match="8 seconds"):
        style.decode(short, None)
    good = tmp_path / "good.wav"
    sf.write(good, _speech([(0.1, 9.0)], 10.0), RATE)
    audio, rate, source = style.decode(good, None)
    assert rate == source == RATE and len(audio) == 10 * RATE


# ── Speaking in a style ─────────────────────────────────────────────────────

DOCUMENT = {"id": "scr_0091", "lines": [
    {"id": "l001", "text": "शाबाश, बहुत बढ़िया!", "emotion": "praising", "intensity": 2, "pause_after_ms": 350},
    {"id": "l002", "text": "अब अगला command सुनिए।", "emotion": "serious", "intensity": 2, "pause_after_ms": 0},
]}


def _stored(data_dir) -> dict:
    audio = _speech([(0.2, 7.8), (8.6, 15.8)], 16.0)
    found = {"name": "Suyal", "clips": [
        {"id": "c01", "start": 0.0, "end": 8.2, "text": "हम coding सीखेंगे।", "emotion": "explaining",
         "intensity": 2, "pace": 5.0},
        {"id": "c02", "start": 8.2, "end": 16.0, "text": "बहुत अच्छे!", "emotion": "praising",
         "intensity": 2, "pace": 5.0}],
        "by_emotion": {"explaining": "c01", "praising": "c02"}, "anchor": "c01",
        "pauses": {"sentence_ms": 500, "paragraph_ms": 1000, "topic_ms": 1300, "clause_ms": 250},
        "warnings": []}
    return style.save("sty_0000abcd", found, audio, RATE)


def _stretcher(stretched: list):
    async def stretch(audio, rate, tempo):
        stretched.append(tempo)
        return np.resize(audio, int(len(audio) / tempo))

    return stretch


def test_every_line_is_spoken_from_its_emotions_clip_again_at_the_clips_speed(data_dir):
    stored = _stored(data_dir)
    calls, stretched = [], []

    async def synthesize(form, uploads):
        calls.append((form, uploads))
        # 6 syllables a second at first, too fast for both clips; at the speed
        # asked for, exactly the clip's pace.
        speech = style.syllables(form["text"]) / 6.0 / float(form.get("speed", 1))
        return _wav(speech + 0.1), {"X-Audio-Id": f"take{len(calls)}"}

    ids: list[str] = []
    spoken = asyncio.run(style.render(stored, DOCUMENT, engine="indicf5", language="Hindi", seed=9,
                                      synthesize=synthesize, stretch=_stretcher(stretched), take_ids=ids))
    clips = [uploads["ref_audio"][0] for _, uploads in calls]
    # Praising; serious falls back to explaining. Each spoken again at its clip's speed.
    assert clips == ["c02.wav", "c02.wav", "c01.wav", "c01.wav"]
    forms = [form for form, _ in calls]
    assert ["speed" in form for form in forms] == [False, True, False, True]
    assert all(float(forms[i]["speed"]) < 1 for i in (1, 3))
    # IndicF5 reads only Indian scripts: the line and its clip's transcript are both converted.
    assert "command" not in forms[2]["text"] and "coding" not in forms[2]["ref_text"]
    assert forms[0]["ref_text"] == "बहुत अच्छे!" and {f["seed"] for f in forms} == {"9"}
    assert not any("emotion" in form for form in forms)  # the clip carries the delivery
    assert ids == ["take1", "take2", "take3", "take4"]  # every take, to leave history
    assert stretched == [] and {line["tempo"] for line in spoken.lines} == {1.0}
    assert [line["speed"] for line in spoken.lines] == [float(forms[1]["speed"]), float(forms[3]["speed"])]
    assert [line["pause_after_ms"] for line in spoken.lines] == [500, 0]
    assert spoken.text == "शाबाश, बहुत बढ़िया! अब अगला command सुनिए।"


def test_an_engine_that_ignores_speed_is_stretched_to_the_clips_pace(data_dir):
    stored = _stored(data_dir)
    calls, stretched = [], []

    async def synthesize(form, uploads):
        calls.append(form)
        return _wav(0.6), {}

    spoken = asyncio.run(style.render(stored, DOCUMENT, engine="voxcpm2", language=None, seed=1,
                                      synthesize=synthesize, stretch=_stretcher(stretched)))
    assert len(calls) == 2 and not any("speed" in form for form in calls)
    assert [line["tempo"] for line in spoken.lines] == stretched and all(t < 1 for t in stretched)
    assert "command" in calls[1]["text"]  # VoxCPM2 reads English as it is


def test_without_a_stretch_every_line_keeps_its_own_pace(data_dir):
    stored = _stored(data_dir)

    async def synthesize(form, uploads):
        return _wav(0.6), {}

    spoken = asyncio.run(style.render(stored, DOCUMENT, engine="voxcpm2", language=None, seed=1,
                                      synthesize=synthesize))
    assert {line["tempo"] for line in spoken.lines} == {1.0}
    assert len(spoken.audio) == pytest.approx(RATE * (0.6 * 2 + 0.5), abs=2)


# ── HTTP ───────────────────────────────────────────────────────────────────

SEG = [{"start": 0.2, "end": 4.0, "text": "पहला वाक्य है।"}, {"start": 4.5, "end": 9.0, "text": "दूसरा वाक्य है।"}]


def _app(monkeypatch, *, running=True, llm=None, finalized=None, forgotten=None):
    from api.routers import generation
    from api.routers import lingo as lingo_router
    from api.routers.lingo import tts as tts_router

    monkeypatch.setattr(ollama_service, "status", lambda: {
        "running": running, "model_present": True, "model": "qwen3:8b", "installed": True,
        "local": True, "url": "http://127.0.0.1:11434"})
    answers = llm or FakeLLM([("पहला वाक्य है।", "explaining", 2), ("दूसरा वाक्य है।", "explaining", 2)],
                             [("शाबाश, बहुत बढ़िया!", "praising", 2)])
    monkeypatch.setattr(director, "Ollama", lambda model=None: answers)

    async def finalize(audio, rate, **kw):
        finalized.append({"samples": audio.shape[-1], "rate": rate, **kw})
        return audio, {"id": "take9", "filename": "take9.wav", "duration": 1.0, "gen_time": 2.0,
                       "_wav_bytes": b"RIFFstyled"}

    monkeypatch.setattr(generation, "_finalize_generation", finalize)
    monkeypatch.setattr(tts_router, "_forget_line_takes", lambda ids: forgotten.append(list(ids)))
    app = FastAPI()
    app.include_router(lingo_router.router)
    seen = []

    @app.post("/transcribe")
    async def fake_transcribe(audio: UploadFile = File(...), mode: str = Form(None)):
        seen.append({"transcribe": mode})
        return {"language": "hi", "segments": SEG}

    @app.post("/generate")
    async def fake_generate(text: str = Form(...), ref_text: str = Form(...), engine: str = Form(...),
                            seed: str = Form(...), ref_audio: UploadFile = File(...)):
        seen.append({"text": text, "ref_text": ref_text, "engine": engine, "clip": ref_audio.filename})
        return Response(_wav(0.5), media_type="audio/wav", headers={"X-Audio-Id": f"line{len(seen)}"})

    app.state.seen = seen
    return app


def _reference() -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, _speech([(0.2, 4.0), (4.5, 9.0)], 9.5, 48000), 48000, format="WAV")
    return buffer.getvalue()


def test_a_reference_becomes_a_style_that_speaks_plain_text(monkeypatch, data_dir):
    finalized, forgotten = [], []
    app = _app(monkeypatch, finalized=finalized, forgotten=forgotten)
    with TestClient(app, client=("127.0.0.1", 5000)) as client:
        res = client.post("/lingo/tts/styles", data={"name": "Suyal"},
                          files={"audio": ("me.wav", _reference(), "audio/wav")})
        assert res.status_code == 200, res.text
        made = res.json()
        assert made["name"] == "Suyal" and made["by_emotion"] == {"explaining": "c01"}
        assert made["clips"][0]["text"] == "पहला वाक्य है। दूसरा वाक्य है।"
        assert app.state.seen == [{"transcribe": "accurate"}]
        sid = made["id"]
        assert [s["id"] for s in client.get("/lingo/tts/styles").json()["styles"]] == [sid]
        assert client.get(f"/lingo/tts/styles/{sid}/clips/c01/audio").content.startswith(b"RIFF")

        res = client.post(f"/lingo/tts/styles/{sid}/speak", json={"text": "शाबाश बहुत बढ़िया", "seed": 4,
                                                                  "match_pace": False})
        assert res.status_code == 200, res.text
        assert res.content == b"RIFFstyled" and res.headers["X-Seed"] == "4"
        [line] = json.loads(base64.b64decode(res.headers["X-Lingo-Style"]))["lines"]
        assert line["clip"] == "c01" and line["emotion"] == "praising" and line["tempo"] == 1.0
        assert app.state.seen[-1]["engine"] == style.DEFAULT_ENGINE
        assert app.state.seen[-1]["clip"] == "c01.wav"
        [saved] = finalized
        assert saved["history_mode"] == "clone" and saved["engine_id"] == "indicf5"
        assert forgotten == [["line2"]]
        assert client.delete(f"/lingo/tts/styles/{sid}").json() == {"deleted": sid}
        assert client.get(f"/lingo/tts/styles/{sid}").status_code == 404


def test_speaking_refuses_an_engine_that_only_copies_the_voice(monkeypatch, data_dir):
    _stored(data_dir)
    app = _app(monkeypatch, finalized=[], forgotten=[])
    with TestClient(app, client=("127.0.0.1", 5000)) as client:
        res = client.post("/lingo/tts/styles/sty_0000abcd/speak", json={"text": "हाँ", "engine": "chatterbox-hi"})
        assert res.status_code == 422 and "indicf5" in res.json()["detail"]
        assert client.get("/lingo/tts/styles/sty_nothere1").status_code == 400
        assert client.get("/lingo/tts/styles/sty_0000ffff").status_code == 404


def test_styles_without_ollama_ask_to_start_it(monkeypatch, data_dir):
    _stored(data_dir)
    app = _app(monkeypatch, running=False, finalized=[], forgotten=[])
    with TestClient(app, client=("127.0.0.1", 5000)) as client:
        made = client.post("/lingo/tts/styles", files={"audio": ("me.wav", _reference(), "audio/wav")})
        spoke = client.post("/lingo/tts/styles/sty_0000abcd/speak", json={"text": "हाँ जी"})
    for res in (made, spoke):
        assert res.status_code == 503 and res.json()["detail"]["code"] == "ollama_offline"
    assert app.state.seen == []  # nothing transcribed or rendered
