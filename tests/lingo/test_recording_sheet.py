"""The recording sheet: one row per dataset line, with its file and training status."""

from __future__ import annotations

import csv
import json

import numpy as np
import soundfile as sf

from lingo.train import dataset, recording_sheet


def _write(path, seconds=2.0, rate=48_000, level=0.3, clip=False):
    t = np.arange(int(seconds * rate)) / rate
    audio = (level * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    if clip:
        audio[:100] = 1.0
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio, rate)


def _folder(tmp_path, lines=None):
    folder = tmp_path / "teacher1"
    folder.mkdir()
    lines = lines or [
        {"id": "l001", "text": "पहली line", "emotion": "neutral", "intensity": 2},
        {"id": "l002", "text": "=SUM(A1)", "emotion": "excited", "intensity": 3},
        {"id": "l161", "text": "दूसरा set", "emotion": "serious", "intensity": 1},
        {"id": "l500", "text": "अपनी line", "emotion": "praising", "intensity": 2},
    ]
    (folder / "script.json").write_text(json.dumps({"id": "scr_8100", "kind": "coverage", "language": "hi-en",
                                                    "lines": lines}, ensure_ascii=False), encoding="utf-8")
    return folder


def _read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    return {row[0]: dict(zip(rows[0], row)) for row in rows[1:]}


def test_prepare_makes_the_folder_and_copies_the_kit_script(tmp_path):
    folder = tmp_path / "new"
    made = recording_sheet.prepare(folder)
    assert (folder / "audio").is_dir() and len(made) == 2
    kit = json.loads((recording_sheet.KIT / "script.json").read_text(encoding="utf-8"))
    assert json.loads((folder / "script.json").read_text(encoding="utf-8")) == kit
    (folder / "script.json").write_text("{}", encoding="utf-8")
    assert recording_sheet.prepare(folder) == [] and (folder / "script.json").read_text() == "{}"


def test_a_new_sheet_lists_every_line_to_record(tmp_path):
    folder = _folder(tmp_path)
    path, counts = recording_sheet.write(folder)
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")  # Excel needs the BOM for Devanagari
    sheet = _read(path)
    assert list(sheet) == ["l001", "l002", "l161", "l500"]
    assert sheet["l001"]["Save as"] == "audio\\l001.wav" and sheet["l001"]["Status"] == "Not recorded"
    assert [sheet[i]["Set"] for i in sheet] == ["1", "1", "2", "extra"]
    assert [sheet[i]["Strength"] for i in sheet] == ["normal", "strongly", "slightly", "normal"]
    assert sheet["l002"]["Line"] == "'=SUM(A1)"  # never run as a formula
    assert sheet["l001"]["Play"] == "" and counts["missing"] == 4


def test_status_follows_the_training_rules(tmp_path):
    folder = _folder(tmp_path)
    _write(folder / "audio" / "l001.wav")
    _write(folder / "audio" / "l002.wav", clip=True)
    _write(folder / "audio" / "l161.wav", seconds=0.5)
    _write(folder / "audio" / "l500.wav", level=0.0001)
    sheet = _read(recording_sheet.write(folder)[0])
    assert sheet["l001"]["Status"] == "Done" and sheet["l001"]["Length (s)"] == "2.0"
    assert sheet["l001"]["Play"].startswith('=HYPERLINK("') and "l001.wav" in sheet["l001"]["Play"]
    assert sheet["l002"]["Status"] == "Done, but re-record if you can" and "clipped" in sheet["l002"]["Problem"]
    assert sheet["l161"]["Status"] == "Re-record: skipped"
    assert sheet["l500"]["Status"] == "Re-record: silent"
    # The same verdicts as the training check.
    report = dataset.check(folder)
    assert {r.line.id for r in report.usable} == {"l001", "l002"}


def test_unreadable_and_low_rate_files(tmp_path):
    folder = _folder(tmp_path)
    (folder / "audio").mkdir()
    (folder / "audio" / "l001.wav").write_bytes(b"not audio")
    _write(folder / "audio" / "l002.wav", rate=8_000)
    sheet = _read(recording_sheet.write(folder)[0])
    assert sheet["l001"]["Status"] == "Re-record: can't be read"
    assert sheet["l002"]["Status"] == "Re-record: sample rate too low"


def test_notes_survive_a_refresh(tmp_path):
    folder = _folder(tmp_path)
    path, _ = recording_sheet.write(folder)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    rows[1][rows[0].index("Notes")] = "बहुत अच्छा, retake 2"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(rows)
    _write(folder / "audio" / "l001.wav")
    sheet = _read(recording_sheet.write(folder)[0])
    assert sheet["l001"]["Notes"] == "बहुत अच्छा, retake 2" and sheet["l001"]["Status"] == "Done"


def test_a_sheet_saved_in_the_wrong_encoding_is_explained(tmp_path):
    folder = _folder(tmp_path)
    (folder / recording_sheet.SHEET).write_bytes("ID,Notes\nl001,caf\xe9".encode("cp1252"))
    try:
        recording_sheet.write(folder)
    except ValueError as exc:
        assert "CSV UTF-8" in str(exc)
    else:
        raise AssertionError("expected a ValueError")


def test_command_prints_a_summary(tmp_path, capsys):
    folder = _folder(tmp_path)
    _write(folder / "audio" / "l001.wav")
    assert recording_sheet.main([str(folder)]) == 0
    out = capsys.readouterr().out
    assert "1 of 4 lines usable" in out and "3 not recorded" in out
