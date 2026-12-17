"""Per-emotion reference clips: stored, listed, replaced and used by the runner."""

from __future__ import annotations

import io

import numpy as np
import pytest
import soundfile as sf
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lingo.core import paths
from lingo.tts import emotion_refs, runner, script
from services.text_normalization import normalize_text


def _wav(seconds: float, sr: int = 24_000) -> bytes:
    buf = io.BytesIO()
    t = np.arange(int(sr * seconds)) / sr
    sf.write(buf, 0.2 * np.sin(2 * np.pi * 220 * t), sr, format="WAV")
    return buf.getvalue()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path / "lingo")
    from api.routers import lingo as lingo_router

    app = FastAPI()
    app.include_router(lingo_router.router)
    return TestClient(app, client=("127.0.0.1", 5000))


def _put(client, emotion="excited", audio=None, transcript="वाह, कमाल है!"):
    return client.put(
        f"/lingo/voices/teacher_1/emotion-refs/{emotion}",
        files={"audio": ("clip.wav", audio if audio is not None else _wav(5), "audio/wav")},
        data={"transcript": transcript},
    )


def test_clip_is_stored_listed_and_replaced(client, tmp_path):
    first = _put(client)
    assert first.status_code == 200, first.text
    assert first.json()["duration_s"] == 5.0
    assert _put(client, audio=_wav(6)).json()["duration_s"] == 6.0  # replace, not duplicate
    clips = client.get("/lingo/voices/teacher_1/emotion-refs").json()["clips"]
    assert [(c["emotion"], c["present"]) for c in clips] == [("excited", True)]
    assert (tmp_path / "lingo" / "voices" / "teacher_1" / "excited.wav").is_file()


@pytest.mark.parametrize(
    ("emotion", "audio", "transcript"),
    [
        ("furious", None, "x"),  # not in the taxonomy
        ("excited", b"not audio", "x"),
        ("excited", _wav(1.0), "x"),  # too short
        ("excited", _wav(31.0, 8000), "x"),  # too long
        ("excited", None, "   "),  # transcript required
    ],
)
def test_bad_clips_are_refused(client, emotion, audio, transcript):
    assert _put(client, emotion, audio, transcript).status_code == 422


def test_bad_voice_id_and_delete(client):
    assert client.get("/lingo/voices/..%5Cx/emotion-refs").status_code in (400, 404)
    _put(client)
    assert client.delete("/lingo/voices/teacher_1/emotion-refs/excited").json() == {"deleted": True}
    assert client.delete("/lingo/voices/teacher_1/emotion-refs/excited").status_code == 404


def test_runner_uses_the_stored_clip_for_reference_engines(client):
    _put(client, emotion="neutral", transcript="आज का पाठ शुरू करते हैं।")
    doc = {"id": "scr_0002", "kind": "generation", "language": "hi-en",
           "lines": [{"id": "l01", "text": "शाबाश!", "emotion": "praising", "intensity": 2}]}
    request = runner.RunRequest(script.parse(doc), engine="moss-tts-v15", profile_id="teacher_1")
    form, files, meta = runner.build_form(request, request.script.lines[0], normalize_text)
    # No praising clip yet: falls back to the neutral one.
    assert files["ref_audio"] == str(emotion_refs.clip_path("teacher_1", "neutral"))
    assert form["ref_text"] == "आज का पाठ शुरू करते हैं।"
    assert meta["emotion_method"] == "emotion_reference"
    # /generate ignores an upload when a profile is named: the clip replaces it.
    assert "profile_id" not in form


def _excited_line_request(engine: str) -> runner.RunRequest:
    doc = {"id": "scr_0003", "kind": "generation", "language": "hi-en",
           "lines": [{"id": "l01", "text": "वाह, सही जवाब!", "emotion": "excited", "intensity": 2}]}
    return runner.RunRequest(script.parse(doc), engine=engine, profile_id="teacher_1")


def test_voxcpm2_continues_the_clip_of_the_lines_emotion(client):
    request = _excited_line_request("voxcpm2")
    line = request.script.lines[0]
    # Only a neutral clip: VoxCPM2 keeps the profile and the written direction.
    _put(client, emotion="neutral", transcript="आज का पाठ शुरू करते हैं।")
    form, files, meta = runner.build_form(request, line, normalize_text)
    assert files == {} and form["profile_id"] == "teacher_1"
    assert form["emotion"] == "excited, energetic"
    assert meta["emotion_method"] == "instruct"
    # An excited clip: the clip and its transcript, no direction (a direction
    # would make VoxCPM2 use the clip for timbre only), no profile.
    _put(client, emotion="excited", transcript="वाह, कमाल है!")
    form, files, meta = runner.build_form(request, line, normalize_text)
    assert files["ref_audio"] == str(emotion_refs.clip_path("teacher_1", "excited"))
    assert form["ref_text"] == "वाह, कमाल है!"
    assert "emotion" not in form and "profile_id" not in form
    assert meta["emotion_method"] == "emotion_reference"
    assert meta["emotion_reference"] == files["ref_audio"]


def test_chatterbox_keeps_exaggeration_with_the_emotion_clip(client):
    _put(client, emotion="excited", transcript="वाह, कमाल है!")
    request = _excited_line_request("chatterbox-hi")
    form, files, meta = runner.build_form(request, request.script.lines[0], normalize_text)
    assert files["ref_audio"] == str(emotion_refs.clip_path("teacher_1", "excited"))
    assert "profile_id" not in form
    assert form["emotion"] == "excited" and float(form["emo_alpha"]) > 0
    assert meta["emotion_method"] == "exaggeration"


def _passage_request(engine: str) -> runner.RunRequest:
    doc = {"id": "scr_0004", "kind": "lesson", "language": "hi-en",
           "lines": [{"id": "l001", "text": "वाह, सही जवाब!", "emotion": "excited", "intensity": 2,
                      "pause_after_ms": 350},
                     {"id": "l002", "text": "अब अगला सवाल।", "emotion": "neutral", "intensity": 2,
                      "pause_after_ms": 0}]}
    return runner.RunRequest(script.parse(doc), engine=engine, profile_id="teacher_1")


def test_a_passage_is_spoken_from_one_clip_on_every_line(client):
    # Each line continuing its own emotion's clip changed the voice at every
    # join (the clips were recorded apart): a passage uses the neutral clip on
    # every line and carries the emotion in a direction, so VoxCPM2 uses the
    # clip for timbre only, the same way on every line.
    _put(client, emotion="neutral", transcript="आज का पाठ शुरू करते हैं।")
    _put(client, emotion="excited", transcript="वाह, कमाल है!")
    request = _passage_request("voxcpm2")
    neutral = str(emotion_refs.clip_path("teacher_1", "neutral"))
    directions = []
    for line in request.script.lines:
        form, files, meta = runner.build_form(request, line, normalize_text)
        assert files["ref_audio"] == neutral and meta["voice_anchor"] == neutral
        assert "profile_id" not in form and meta["emotion_method"] == "instruct"
        directions.append(form["emotion"])
    # Neutral gets the steady direction, never none (none would continue the clip).
    assert directions == ["excited, energetic", "natural, steady voice"]


def test_a_passage_without_a_neutral_clip_keeps_the_profile(client):
    _put(client, emotion="excited", transcript="वाह, कमाल है!")
    request = _passage_request("voxcpm2")
    form, files, meta = runner.build_form(request, request.script.lines[0], normalize_text)
    assert files == {} and form["profile_id"] == "teacher_1"
    assert form["emotion"] == "excited, energetic" and meta["voice_anchor"] == "teacher_1"


def test_passage_clip_per_engine(client):
    _put(client, emotion="neutral", transcript="आज का पाठ शुरू करते हैं।")
    _put(client, emotion="excited", transcript="वाह, कमाल है!")
    # Chatterbox carries the emotion in exaggeration: one clip too.
    request = _passage_request("chatterbox-hi")
    form, files, _ = runner.build_form(request, request.script.lines[0], normalize_text)
    assert files["ref_audio"] == str(emotion_refs.clip_path("teacher_1", "neutral"))
    assert form["emotion"] == "excited" and float(form["emo_alpha"]) > 0
    # Engines whose only emotion control is the clip keep each emotion's clip.
    request = _passage_request("moss-tts-v15")
    _, files, _ = runner.build_form(request, request.script.lines[0], normalize_text)
    assert files["ref_audio"] == str(emotion_refs.clip_path("teacher_1", "excited"))
