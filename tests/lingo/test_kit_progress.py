"""Teacher progress: every recording step of a kit, its percentage, and what is next."""

from __future__ import annotations

import csv
import datetime as dt
import json
import re
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from lingo.core import taxonomy
from lingo.train import dataset, kit_progress, recording_kit, recording_page
from lingo.validate import sample

ROOT = Path(__file__).resolve().parents[2]
TODAY = dt.date(2026, 12, 14)
LINES = [
    {"id": "l001", "text": "पहली line", "emotion": "neutral", "intensity": 2},
    {"id": "l002", "text": "दूसरी line", "emotion": "excited", "intensity": 3},
    {"id": "l003", "text": "तीसरी line", "emotion": "serious", "intensity": 1},
]


def _kit(tmp_path, teacher_id="priya", teacher="Priya Sharma"):
    script = tmp_path / "script.json"
    script.write_text(json.dumps({"id": "scr_8100", "kind": "coverage", "language": "hi-en", "lines": LINES},
                                 ensure_ascii=False), encoding="utf-8")
    return recording_kit.make(teacher_id, teacher, tmp_path / "drive", script=script)


def tagged_wav(path: Path, comment: str, seconds: float = 2.0, rate: int = 48_000) -> None:
    """24-bit mono WAV laid out like the recording page writes it (LIST/INFO/ICMT before data)."""
    samples = 0.3 * np.sin(2 * np.pi * 220 * np.arange(int(seconds * rate)) / rate)
    ints = np.round(samples * 8388607).astype(np.int32) & 0xFFFFFF
    pcm = np.stack([ints & 255, (ints >> 8) & 255, (ints >> 16) & 255], axis=1).astype(np.uint8).tobytes()
    text = comment.encode("ascii") + b"\0"
    text += b"\0" * (len(text) % 2)
    info = b"INFO" + b"ICMT" + struct.pack("<I", len(text)) + text
    chunks = b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 3, 3, 24)
    chunks += b"LIST" + struct.pack("<I", len(info)) + info + b"data" + struct.pack("<I", len(pcm)) + pcm
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"RIFF" + struct.pack("<I", 4 + len(chunks)) + b"WAVE" + chunks)


def _signed(tmp_path, teacher_id="priya", teacher="Priya Sharma"):
    folder = _kit(tmp_path, teacher_id, teacher)
    kit_progress.mark(folder, "consent", "signed", date="2026-12-01")
    return folder


def _by_id(progress: dict) -> dict:
    return {step["id"]: step for step in progress["steps"]}


def _clip(folder: Path, emotion: str, seconds: float = 9.0, tag: str | None = None) -> None:
    kit = dataset.kit_id(folder)
    tagged_wav(folder / "emotion" / f"{emotion}.wav", tag or f"lingo;kit={kit};clip={emotion}", seconds=seconds)


def _line(folder: Path, line_id: str) -> None:
    tagged_wav(folder / "audio" / f"{line_id}.wav", f"lingo;kit={dataset.kit_id(folder)};line={line_id}")


# ── Steps and percentages ────────────────────────────────────────────────────

def test_a_new_kit_waits_on_consent(tmp_path):
    progress = kit_progress.compute(_kit(tmp_path), today=TODAY)
    assert [s["id"] for s in progress["steps"]] == kit_progress.STEP_IDS
    assert progress["overall"] == 0 and progress["consent"] is False
    assert all(s["percent"] == 0 for s in progress["steps"])
    assert progress["next"] == ["Read and sign the consent form with the Lingo team. Recording opens once they have it."]


def test_home_recordings_count_toward_their_steps_and_the_whole(tmp_path):
    folder = _signed(tmp_path)
    for emotion in taxonomy.emotion_ids()[:4]:
        _clip(folder, emotion)
    _line(folder, "l001")
    steps = _by_id(kit_progress.compute(folder, today=TODAY))
    assert steps["consent"]["percent"] == 100 and steps["consent"]["date"] == "2026-12-01"
    assert (steps["emotion_clips"]["done"], steps["emotion_clips"]["total"], steps["emotion_clips"]["percent"]) == (4, 8, 50)
    # The test kit has 3 lines, all in set 1.
    assert (steps["voice_set_1"]["done"], steps["voice_set_1"]["total"], steps["voice_set_1"]["percent"]) == (1, 3, 33)
    assert steps["voice_sets_2_3"]["total"] == 0
    progress = kit_progress.compute(folder, today=TODAY)
    weight = sum(s["hours"] for s in kit_progress.STEPS if s["id"] != "voice_sets_2_3")  # no such lines here
    assert progress["overall"] == round((0.5 * 50 + 1.5 * 33) / weight)
    assert progress["next"][0] == "At home: record 8 emotion clips: 4 of 8 still to record."


def test_bad_and_misplaced_clips_are_listed_to_record_again(tmp_path):
    folder = _signed(tmp_path)
    _clip(folder, "neutral")
    _clip(folder, "excited", seconds=2.0)                                       # too short
    _clip(folder, "serious", tag=f"lingo;kit={dataset.kit_id(folder)};clip=praising")  # renamed
    _clip(folder, "praising", tag="lingo;kit=ravi-00000000;clip=praising")      # another kit
    progress = kit_progress.compute(folder, today=TODAY)
    assert _by_id(progress)["emotion_clips"]["done"] == 1
    redo = {r["id"]: r for r in progress["redo"]}
    assert set(redo) == {"excited", "serious", "praising"} and not any(r["optional"] for r in redo.values())
    assert "aim for 8-10 s" in redo["excited"]["reason"]
    assert "praising" in redo["serious"]["reason"] and "another recording kit" in redo["praising"]["reason"]
    assert progress["next"][0].startswith("Re-record 3 takes")


def test_studio_steps_follow_the_team_marks(tmp_path):
    folder = _signed(tmp_path)
    for emotion in taxonomy.emotion_ids():
        _clip(folder, emotion)
    for line_id in ("l001", "l002", "l003"):
        _line(folder, line_id)
    progress = kit_progress.compute(folder, today=TODAY)
    assert progress["next"] == ["In the studio: the team will book your face test with you."]
    kit_progress.mark(folder, "face_test", "booked", date="2027-01-05", note="Bring a plain T-shirt")
    progress = kit_progress.compute(folder, today=TODAY)
    face = _by_id(progress)["face_test"]
    assert (face["mark"], face["date"], face["note"], face["percent"], face["state"]) == (
        "booked", "2027-01-05", "Bring a plain T-shirt", 0, "in_progress")
    assert progress["next"] == ["In the studio: face test on 2027-01-05."]
    kit_progress.mark(folder, "face_test", "recorded")
    assert _by_id(kit_progress.compute(folder, today=TODAY))["face_test"]["percent"] == 50
    kit_progress.mark(folder, "face_test", "passed")
    kit_progress.mark(folder, "pilot", "done")
    kit_progress.mark(folder, "full_sessions", "done")
    progress = kit_progress.compute(folder, today=TODAY)
    assert progress["overall"] == 100 and progress["next"] == ["Everything is recorded. Thank you!"]


def test_a_withdrawal_stops_everything(tmp_path):
    folder = _signed(tmp_path)
    kit_progress.mark(folder, "consent", "withdrawn", date="2026-12-10")
    progress = kit_progress.compute(folder, today=TODAY)
    assert progress["consent"] is False and _by_id(progress)["consent"]["withdrawn"] == "2026-12-10"
    assert "withdrew" in progress["next"][0]


def test_studio_takes_in_the_data_folder_count_for_the_linked_speaker(tmp_path):
    data = sample.build(tmp_path / "data")
    take = next(data.glob("sessions/*/takes/*/take.json"))
    doc = json.loads(take.read_text(encoding="utf-8"))
    take.write_text(json.dumps({**doc, "status": "approved"}), encoding="utf-8")
    folder = _signed(tmp_path)
    assert "minutes" not in _by_id(kit_progress.compute(folder, data))["pilot"]  # not linked yet
    kit_progress.link_speaker(folder, sample.SPEAKER)
    pilot = _by_id(kit_progress.compute(folder, data, today=TODAY))["pilot"]
    assert pilot["minutes"] > 0 and pilot["target_minutes"] == 30 and pilot["percent"] < 100
    assert pilot["emotions_short"]  # a 3-second take leaves every emotion short
    with pytest.raises(kit_progress.ProgressError, match="spk_001"):
        kit_progress.link_speaker(folder, "priya")


@pytest.mark.parametrize("step, state, date, message", [
    ("voice_set_1", "done", None, "Only these steps"),
    ("face_test", "done", None, "can be marked"),
    ("face_test", "booked", None, "booked date"),
    ("consent", "signed", None, "signing date"),
    ("pilot", "booked", "5 Jan", "not a date"),
])
def test_bad_marks_are_refused(tmp_path, step, state, date, message):
    with pytest.raises(kit_progress.ProgressError, match=message):
        kit_progress.mark(_kit(tmp_path), step, state, date=date)


def test_marks_clear(tmp_path):
    folder = _signed(tmp_path)
    kit_progress.mark(folder, "pilot", "booked", date="2027-01-20")
    kit_progress.mark(folder, "pilot", "clear")
    kit_progress.mark(folder, "consent", "clear")
    kit = json.loads((folder / "kit.json").read_text(encoding="utf-8"))
    assert "consent" not in kit and kit["studio"] == {}


# ── The team's overview and the command ──────────────────────────────────────

def test_refresh_writes_every_kit_and_the_overview(tmp_path, capsys):
    first = _signed(tmp_path)
    _kit(tmp_path, "ravi", "Ravi Kumar")
    _clip(first, "neutral")
    root = first.parent
    (root / "not-a-kit").mkdir()
    assert kit_progress.main(["refresh", str(root)]) == 0
    printed = capsys.readouterr().out
    assert "Priya Sharma: " in printed and "Ravi Kumar: 0%" in printed
    progress = json.loads((first / "progress.json").read_text(encoding="utf-8"))
    assert _by_id(progress)["emotion_clips"]["done"] == 1
    page = json.loads(re.search(r"const DATA = (\{.*?\});\n", (first / "record.html").read_text(encoding="utf-8"),
                                re.S).group(1))
    assert page["progress"]["generated_at"] == progress["generated_at"]
    with (root / "progress-overview.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0][:3] == ["Teacher", "Kit", "Overall %"] and [r[0] for r in rows[1:]] == ["Priya Sharma", "Ravi Kumar"]
    overview = (root / "progress-overview.html").read_text(encoding="utf-8")
    assert "Priya Sharma" in overview and "Ravi Kumar" in overview and "8 emotion clips" in overview


def test_mark_command(tmp_path, capsys):
    folder = _kit(tmp_path)
    assert kit_progress.main(["mark", str(folder), "consent", "signed", "--date", "2026-12-01"]) == 0
    assert "8 emotion clips" in capsys.readouterr().out
    assert json.loads((folder / "progress.json").read_text(encoding="utf-8"))["consent"] is True
    assert kit_progress.main(["mark", str(folder), "face_test", "booked"]) == 1
    assert kit_progress.main(["speaker", str(folder), "spk_007"]) == 0
    assert json.loads((folder / "kit.json").read_text(encoding="utf-8"))["speaker"] == "spk_007"
    assert kit_progress.main(["refresh", str(folder.parent), "--data", str(tmp_path / "missing")]) == 1


def test_refreshing_a_kit_keeps_the_team_marks(tmp_path):
    folder = _signed(tmp_path)
    kit_progress.mark(folder, "pilot", "booked", date="2027-01-20")
    _clip(folder, "neutral")
    recording_kit.make("priya", "Priya Sharma", folder.parent)
    kit = json.loads((folder / "kit.json").read_text(encoding="utf-8"))
    assert kit["consent"] == {"signed": "2026-12-01"} and kit["studio"]["pilot"]["date"] == "2027-01-20"
    assert (folder / "emotion" / "neutral.wav").is_file()


# ── In a real browser ────────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", ["progress", "locked"])
def test_progress_page_in_a_real_browser(tmp_path, mode):
    node = shutil.which("node")
    if node is None or not (ROOT / "node_modules" / "playwright").is_dir():
        pytest.skip("needs node and the repository's Playwright")
    folder = _kit(tmp_path)
    if mode == "progress":
        kit_progress.mark(folder, "consent", "signed", date="2026-12-01")
        _clip(folder, "excited", seconds=2.0)  # the team's check lists it to record again
        kit_progress.write(folder)
        (folder / "emotion" / "excited.wav").unlink()  # the browser's folder starts empty either way
    out = tmp_path / "out"
    out.mkdir()
    done = subprocess.run([shutil.which("node"), str(Path(__file__).with_name("recording_page_check.js")), str(ROOT),
                           str(folder / recording_page.PAGE), str(out), mode],
                          capture_output=True, text=True, timeout=180, check=False)
    if done.returncode == 3:
        pytest.skip("no browser for Playwright")
    assert done.returncode == 0, done.stdout + done.stderr
    if mode == "progress":
        saved = out / "neutral.wav"
        assert dataset.recording_tag(saved) == {"kit": dataset.kit_id(folder), "clip": "neutral"}
        status = dataset.recording_status(saved, "neutral", dataset.kit_id(folder),
                                          seconds_range=kit_progress.CLIP_SECONDS, tag_key="clip")
        assert status["state"] == "ok", status
