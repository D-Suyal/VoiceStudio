"""Taxonomies are consistent and the schemas accept good files and reject bad ones."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from lingo.core import schemas, taxonomy  # noqa: E402


def test_face_channels_are_52_blendshapes_plus_7_angles():
    channels = taxonomy.face_channels()
    assert len(channels) == 59
    assert len(set(channels)) == 59
    assert channels[:2] == ["eyeBlinkLeft", "eyeLookDownLeft"]
    assert channels[51] == "tongueOut"


def test_skeleton_is_one_tree_of_44_bones():
    data = taxonomy.load("skeleton.v1")
    names = [b["name"] for b in data["bones"]]
    assert len(names) == 44 and len(set(names)) == 44
    roots = [b for b in data["bones"] if b["parent"] is None]
    assert [b["name"] for b in roots] == ["Hips"]
    assert all(b["parent"] in names for b in data["bones"] if b["parent"])


def test_emotion_map_covers_every_emotion():
    emotions = set(taxonomy.emotion_ids())
    assert len(emotions) == 8
    emap = taxonomy.load("emotion_map.v1")
    for engine, entry in emap["engines"].items():
        if entry["method"] in ("instruct", "exaggeration"):
            assert set(entry["emotions"]) == emotions, engine
    assert set(emap["audio2face"]["emotions"]) == emotions
    assert set(emap["procedural"]["emotions"]) == emotions
    assert set(emap["gesture_energy"]) == emotions


def test_latest_and_unknown_taxonomy():
    assert taxonomy.latest("emotions") == "emotions.v1"
    with pytest.raises(taxonomy.UnknownTaxonomy):
        taxonomy.load("emotions.v99")
    with pytest.raises(taxonomy.UnknownTaxonomy):
        taxonomy.load("../secrets")


def test_every_schema_is_a_valid_draft_2020_12_schema():
    assert len(schemas.available()) >= 12
    for name in schemas.available():
        schemas._validator(name)  # check_schema raises on an invalid schema


GOOD = {
    "script": {
        "id": "scr_0007", "kind": "lesson", "title": "Fractions", "language": "hi-en", "numbers": "hi",
        "lines": [
            {"id": "l01", "text": "नमस्ते बच्चों! आज हम fractions के बारे में पढ़ेंगे।",
             "emotion": "excited", "intensity": 2, "gesture_cue": "emblem:namaste"},
            {"id": "l03", "text": "अगर एक pizza के 4 टुकड़े करें", "emotion": "explaining",
             "intensity": 2, "gesture_cue": "counting:4"},
        ],
    },
    "emotion": {
        "format": "lingo.emotion/1", "taxonomy": "emotions.v1",
        "segments": [{"sentence": "l01", "start": 0.62, "end": 4.10, "emotion": "excited",
                      "intensity": 2, "source": "directed", "review": "confirmed"}],
    },
    "face": {
        "format": "lingo.face/1", "fps": 60, "start": 0.0, "frame_count": 2,
        "channels": taxonomy.face_channels(),
        "units": {"blendshapes": "0..1", "angles": "degrees"},
        "frames": [[0.0] * 59, [0.1] * 59],
    },
    "gestures": {
        "format": "lingo.gestures/1", "taxonomy": "gestures.v1",
        "segments": [{"id": "g2", "start": 8.95, "end": 10.4, "type": "counting", "hand": "right",
                      "count": 4, "anchor_word": "चार", "library": True}],
    },
    "take": {
        "id": "tk_0001", "session": "ses_20261215_spk001", "speaker": "spk_001", "script": "scr_0007",
        "lines": ["l01", "l03"], "attempt": 2, "raw": {"audio": "raw/audio_mic.wav"},
        "sync": {"method": "clap+xcorr", "reference": "audio", "offsets_s": {"cam_a": 1.087}, "max_error_ms": 6},
        "duration_s": 41.8, "status": "recorded",
    },
}


@pytest.mark.parametrize("name", sorted(GOOD))
def test_good_documents_pass(name):
    assert schemas.validate(name, GOOD[name]) == []


def _broken(name, mutate):
    doc = copy.deepcopy(GOOD[name])
    mutate(doc)
    return schemas.validate(name, doc)


def test_bad_documents_fail_with_a_location():
    problems = _broken("face", lambda d: d["frames"].append([0.0] * 58))
    assert problems and problems[0].path.startswith("frames")
    assert _broken("script", lambda d: d["lines"][0].update(intensity=5))
    assert _broken("script", lambda d: d["lines"][0].update(id="line-1"))
    assert _broken("emotion", lambda d: d.update(format="lingo.emotion/2"))
    assert _broken("gestures", lambda d: d["segments"][0].update(hand="feet"))
    assert _broken("take", lambda d: d.update(status="done"))
    assert _broken("take", lambda d: d.pop("raw"))
