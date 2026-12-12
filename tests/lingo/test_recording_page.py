"""The recording page: lines and training rules built in; records into audio/<id>.wav."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import soundfile as sf

from lingo.train import dataset, recording_page, recording_sheet

ROOT = Path(__file__).resolve().parents[2]
LINES = [
    {"id": "l001", "text": "पहली line", "emotion": "neutral", "intensity": 2},
    {"id": "l002", "text": "</script><b>दूसरी", "emotion": "excited", "intensity": 3},
    {"id": "l161", "text": "तीसरी line", "emotion": "serious", "intensity": 1},
]


def _folder(tmp_path) -> Path:
    folder = tmp_path / "teacher1"
    (folder / "audio").mkdir(parents=True)
    (folder / "script.json").write_text(json.dumps({"id": "scr_8100", "kind": "coverage", "language": "hi-en",
                                                    "lines": LINES}, ensure_ascii=False), encoding="utf-8")
    return folder


def _data(html: str) -> dict:
    return json.loads(re.search(r"const DATA = (\{.*?\});\n", html, re.S).group(1))


def test_page_carries_the_lines_and_the_training_rules(tmp_path):
    html = recording_page.page(_folder(tmp_path))
    data = _data(html)
    assert data["dataset"] == "teacher1" and data["script_id"] == "scr_8100"
    assert [line["id"] for line in data["lines"]] == ["l001", "l002", "l161"]
    assert data["rules"] == {"min_seconds": dataset.MIN_LINE_S, "max_seconds": dataset.MAX_LINE_S,
                             "min_sample_rate": dataset.MIN_SAMPLE_RATE, "clip_level": dataset.CLIP_LEVEL,
                             "max_clipped_samples": dataset.MAX_CLIPPED_SAMPLES,
                             "silence_dbfs": dataset.SILENCE_DBFS}
    assert [e["id"] for e in data["emotions"]][:2] == ["neutral", "explaining"]
    assert "</script><b>" not in html.split("const DATA = ", 1)[1].split(";\n", 1)[0]


def test_the_sheet_command_also_writes_the_page(tmp_path, capsys):
    folder = _folder(tmp_path)
    assert recording_sheet.main([str(folder)]) == 0
    assert (folder / recording_page.PAGE).is_file() and (folder / recording_sheet.SHEET).is_file()
    assert "record.html" in capsys.readouterr().out


def test_page_script_is_valid_javascript(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("no node")
    script = recording_page.page(_folder(tmp_path)).split("<script>", 1)[1].split("</script>", 1)[0]
    (tmp_path / "page.js").write_text(script, encoding="utf-8")
    done = subprocess.run([node, "--check", str(tmp_path / "page.js")], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("mode", ["folder", "download"])
def test_recording_in_a_real_browser_makes_a_training_ready_file(tmp_path, mode):
    """Fake microphone and folder: set up, refuse a short take, keep a good one, re-record."""
    node = shutil.which("node")
    if node is None or not (ROOT / "node_modules" / "playwright").is_dir():
        pytest.skip("needs node and the repository's Playwright")
    folder = _folder(tmp_path)
    page = recording_page.write(folder)
    out = tmp_path / "out"
    out.mkdir()
    done = subprocess.run([node, str(Path(__file__).with_name("recording_page_check.js")), str(ROOT), str(page),
                           str(out), mode], capture_output=True, text=True, timeout=180, check=False)
    if done.returncode == 3:
        pytest.skip("no browser for Playwright")
    assert done.returncode == 0, done.stdout + done.stderr
    saved = out / "l001.wav"
    info = sf.info(str(saved))
    assert info.subtype == "PCM_24" and info.channels == 1
    status = dataset.recording_status(saved)
    assert status["state"] == "ok", status
