"""Track 3 and 2.5: lip sync from aligned letters, and eyes, brows, head and emotion by rule."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from lingo.core import schemas, taxonomy
from lingo.data.align import Char, Word
from lingo.expression import animate, features, preview, rules
from lingo.expression.__main__ import main
from lingo.face import lipsync

ROOT = Path(__file__).resolve().parents[2]


def _chars(*spec):
    """spec: (letter, start, end, word index)."""
    return [Char(letter, start, end, 0.9, word) for letter, start, end, word in spec]


def _visemes(chars):
    return [k[3] for k in lipsync.keyframes(chars)]


# ── Letters to mouth shapes ──────────────────────────────────────────────────

def test_letters_map_to_mouth_shapes():
    # पानी: प closed, ा open, न teeth, ी spread
    assert _visemes(_chars(("प", 0.0, 0.1, 0), ("ा", 0.1, 0.2, 0), ("न", 0.2, 0.3, 0), ("ी", 0.3, 0.4, 0))) == [
        "closed", "open", "teeth", "spread"]


def test_inherent_vowel_inside_a_word_but_not_at_its_end():
    # कल: क carries अ, the final ल doesn't
    assert _visemes(_chars(("क", 0.0, 0.1, 0), ("ल", 0.2, 0.3, 0))) == ["velar", "mid", "teeth"]
    # क्या: the halant takes the vowel away from क
    assert _visemes(_chars(("क", 0.0, 0.1, 0), ("्", 0.1, 0.12, 0), ("य", 0.12, 0.2, 0), ("ा", 0.2, 0.3, 0))) == [
        "velar", "palatal", "open"]


def test_nukta_and_nasal():
    assert _visemes(_chars(("फ", 0.0, 0.1, 0), ("़", 0.1, 0.12, 0))) == ["labiodental"]
    assert _visemes(_chars(("ज", 0.0, 0.1, 0), ("़", 0.1, 0.12, 0), ("ा", 0.12, 0.2, 0))) == ["teeth", "open"]
    assert _visemes(_chars(("ह", 0.0, 0.1, 0), ("ा", 0.1, 0.2, 0), ("ँ", 0.2, 0.3, 0))) == ["velar", "open", "open"]


def test_lips_close_on_p_b_m_and_rest_in_silence():
    chars = _chars(("आ", 0.30, 0.45, 0), ("म", 0.45, 0.50, 0), ("आ", 0.50, 0.65, 0))
    loud = np.full(150, 0.1)
    mouth = lipsync.mouth(chars, 1.5, loud)
    frame = round(0.475 * 60)
    assert mouth["jawOpen"][frame] <= 0.06 and mouth["mouthPressLeft"][frame] >= 0.4
    assert mouth["jawOpen"][round(0.37 * 60)] > 0.25  # open on आ
    assert mouth["jawOpen"][round(1.4 * 60)] < 0.01  # silence after the word
    assert all(0 <= v.min() and v.max() <= 1 for v in mouth.values())


def test_the_jaw_follows_loudness():
    chars = _chars(("आ", 0.2, 0.6, 0), ("आ", 0.8, 1.2, 1))
    loud = np.concatenate([np.full(70, 0.02), np.full(80, 0.2)])  # the second vowel is louder
    mouth = lipsync.mouth(chars, 1.5, loud)
    assert mouth["jawOpen"][round(1.0 * 60)] > mouth["jawOpen"][round(0.4 * 60)]


# ── Speech features ──────────────────────────────────────────────────────────

def test_pitch_of_a_tone():
    t = np.arange(16000) / 16000
    f0 = features.pitch(0.3 * np.sin(2 * np.pi * 200 * t))
    assert np.median(f0[f0 > 0]) == pytest.approx(200, rel=0.03)


def test_stressed_words_stand_out_and_are_spaced():
    words = [Word(f"w{i}", i * 0.5, i * 0.5 + 0.4, 0.9) for i in range(8)]
    level = np.full(400, 0.05)
    for index in (1, 2, 6):  # 1 and 2 are only 0.5 s apart
        level[int(index * 50): int(index * 50 + 40)] = 0.4
    chosen = features.stressed_words(words, level, np.zeros(400))
    assert 6 in chosen and len({1, 2} & set(chosen)) == 1


# ── Eyes, brows, head ────────────────────────────────────────────────────────

def test_blinks_are_seeded_and_keep_their_rate():
    first = rules.blinks(600, "neutral", np.random.default_rng(3), 8.0)
    assert np.array_equal(first, rules.blinks(600, "neutral", np.random.default_rng(3), 8.0))
    counts = [int(np.sum(np.diff((rules.blinks(3600, "neutral", np.random.default_rng(s), None) > 0.5)
                                 .astype(int)) == 1)) for s in range(60)]
    assert np.mean(counts) == pytest.approx(17, rel=0.15)


def test_a_question_ends_with_eyes_on_the_viewer_and_a_tilt():
    words = [Word("a", 0.2, 0.8, 0.9), Word("b", 1.0, 1.6, 0.9), Word("c", 1.8, 2.4, 0.9)]
    yaw, pitch = rules.gaze(180, "explaining", np.random.default_rng(1), words, question=True)
    frame = round(1.9 * 60)
    assert yaw[frame] == 0 and pitch[frame] == 0
    head = rules.head(180, "neutral", 2, np.random.default_rng(1), words, [], question=True)
    assert head["roll"][round(2.4 * 60)] > 3


def test_nods_on_stressed_words():
    words = [Word("a", 0.5, 0.9, 0.9)]
    calm = rules.head(120, "neutral", 2, np.random.default_rng(1), words, [], False)
    nod = rules.head(120, "neutral", 2, np.random.default_rng(1), words, [0], False)
    frame = round(0.58 * 60)
    assert nod["pitch"][frame] < calm["pitch"][frame] - 1.5


def test_eye_blendshapes_follow_the_angles():
    shapes = rules.eye_blendshapes(np.array([12.5, -25.0]), np.array([10.0, -20.0]))
    assert shapes["eyeLookOutLeft"][0] == 0.5 and shapes["eyeLookInRight"][0] == 0.5
    assert shapes["eyeLookOutRight"][1] == 1.0 and shapes["eyeLookDownLeft"][1] == 1.0
    assert shapes["eyeLookUpLeft"][0] == 0.5


def test_emotion_face_scales_with_strength():
    strong = rules.emotion_face("praising", 3, 60)["mouthSmileLeft"][-1]
    slight = rules.emotion_face("praising", 1, 60)["mouthSmileLeft"][-1]
    assert strong == pytest.approx(0.55) and slight == pytest.approx(0.275)
    assert rules.emotion_face("neutral", 3, 60) == {}


# ── The whole line ───────────────────────────────────────────────────────────

class FakeAligner:
    """Words and letters at fixed times: what Aligner.align_detailed returns."""

    def align_detailed(self, audio, words, custom=None):
        timed, letters, moment = [], [], 0.3
        for number, word in enumerate(words):
            spelled = word if not word.isascii() else "कलम"
            start = moment
            for letter in spelled:
                letters.append(Char(letter, moment, moment + 0.08, 0.9, number))
                moment += 0.08
            timed.append(Word(word, start, moment, 0.9))
            moment += 0.12
        return timed, letters


def _speech(seconds=3.0):
    t = np.arange(int(seconds * 16000)) / 16000
    return (0.2 * np.sin(2 * np.pi * 180 * t) * (np.sin(2 * np.pi * 2 * t) > 0)).astype(np.float32)


def test_build_writes_valid_face_and_emotion():
    face, emotion, feats = animate.build(_speech(), "समझ आया, code?", "questioning", 2, FakeAligner(), seed=7)
    assert schemas.validate("face", face) == [] and schemas.validate("emotion", emotion) == []
    assert face["frame_count"] == len(face["frames"]) == 180 and face["channels"] == taxonomy.face_channels()
    frames = np.array(face["frames"])
    assert frames[:, :52].min() >= 0 and frames[:, :52].max() <= 1
    assert emotion["segments"][0]["emotion"] == "questioning" and feats.question
    again, _, _ = animate.build(_speech(), "समझ आया, code?", "questioning", 2, FakeAligner(), seed=7)
    assert again["frames"] == face["frames"]  # the same line animates the same way
    with pytest.raises(ValueError, match="Unknown emotion"):
        animate.build(_speech(), "a", "angry", 2, FakeAligner())


@pytest.fixture
def line(tmp_path):
    folder = tmp_path / "outputs" / "l07"
    folder.mkdir(parents=True)
    sf.write(folder / "audio.wav", _speech(), 16000)
    (folder / "meta.json").write_text(json.dumps({"line_id": "l07", "text": "समझ आया?", "spoken_text": "समझ आया?",
                                                  "emotion": "questioning", "intensity": 3, "seed": 1007},
                                                 ensure_ascii=False), encoding="utf-8")
    return folder


def test_animate_line_writes_face_emotion_and_preview(line):
    result = animate.animate_line(line, FakeAligner(), preview=True)
    assert result["line"] == "l07" and result["frames"] == 180 and result["question"]
    assert {"face.json", "emotion.json", "preview.html"} <= {p.name for p in line.iterdir()}
    assert animate.line_folders(line.parent) == [line] == animate.line_folders(line)


def test_preview_script_is_valid_javascript(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("no node")
    face, _, _ = animate.build(_speech(), "आज हम", "neutral", 2, FakeAligner())
    script = preview.page(face, {"line_id": "l01"}).split("<script>", 1)[1].split("</script>", 1)[0]
    (tmp_path / "page.js").write_text(script, encoding="utf-8")
    done = subprocess.run([node, "--check", str(tmp_path / "page.js")], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr


def test_preview_plays_in_a_real_browser(line, tmp_path):
    node = shutil.which("node")
    if node is None or not (ROOT / "node_modules" / "playwright").is_dir():
        pytest.skip("needs node and the repository's Playwright")
    animate.animate_line(line, FakeAligner(), preview=True)
    check = tmp_path / "check.js"
    check.write_text("""
const path = require("path");
const { chromium } = require(path.join(process.argv[2], "node_modules", "playwright"));
(async () => {
  let browser;
  for (const channel of ["msedge", "chrome", undefined]) {
    try { browser = await chromium.launch({ channel, headless: true }); break; } catch (_) {}
  }
  if (!browser) { console.log("SKIP"); process.exit(3); }
  const page = await browser.newPage();
  const errors = []; page.on("pageerror", (e) => errors.push(String(e)));
  await page.goto("file:///" + process.argv[3].replace(/\\\\/g, "/"));
  await page.waitForTimeout(300);
  const mouth = await page.getAttribute("#mouth", "d");
  const about = await page.textContent("#about");
  console.log(JSON.stringify({ errors, mouth, about }));
  await browser.close();
})();
""", encoding="utf-8")
    done = subprocess.run([node, str(check), str(ROOT), str(line / "preview.html")], capture_output=True, text=True,
                          timeout=120, check=False)
    if done.returncode == 3:
        pytest.skip("no browser")
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert result["errors"] == [] and result["mouth"].startswith("M") and "questioning" in result["about"]


def test_command_line_without_lines_or_model(tmp_path, monkeypatch, capsys):
    assert main(["animate", str(tmp_path)]) == 1
    assert "No generated lines" in capsys.readouterr().out
