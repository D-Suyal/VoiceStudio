"""The recording page: record each dataset line straight into ``audio/<id>.wav``.

``record.html`` is written into the dataset folder next to the recording
sheet. It opens in Chrome or Edge with no app or internet: the speaker picks
the dataset folder once, turns on the microphone, and every kept take is saved
under its line id as 24-bit mono WAV, recorded without the browser's echo
cancelling, noise suppression or automatic gain. Each take is checked with the
training rules below (``lingo.train.dataset``) before it can be kept. In
browsers that can't write to a folder, kept takes are downloaded instead.
"""

from __future__ import annotations

import json
from pathlib import Path

from lingo.core import taxonomy
from lingo.train import dataset

TEMPLATE = Path(__file__).with_name("recording_page.html")
PAGE = "record.html"


def rules() -> dict:
    """The per-file training rules, so the page and training agree."""
    return {
        "min_seconds": dataset.MIN_LINE_S,
        "max_seconds": dataset.MAX_LINE_S,
        "min_sample_rate": dataset.MIN_SAMPLE_RATE,
        "clip_level": dataset.CLIP_LEVEL,
        "max_clipped_samples": dataset.MAX_CLIPPED_SAMPLES,
        "silence_dbfs": dataset.SILENCE_DBFS,
    }


def page(folder: Path) -> str:
    document = json.loads((folder / "script.json").read_text(encoding="utf-8"))
    kit = None
    try:
        raw = json.loads((folder / dataset.KIT_FILE).read_text(encoding="utf-8"))
        kit = {"kit_id": raw["kit_id"], "teacher": raw.get("teacher", "")}
    except (OSError, ValueError, KeyError, TypeError):
        pass  # a dataset folder made without a kit
    data = {
        "dataset": folder.name,
        "kit": kit,
        "script_id": document.get("id", ""),
        "lines": [{"id": line["id"], "text": line["text"], "emotion": line["emotion"],
                   "intensity": line.get("intensity")} for line in document["lines"]],
        "emotions": [{"id": e["id"], "label": e["label"], "note": e["note"]}
                     for e in taxonomy.load("emotions.v1")["emotions"]],
        "rules": rules(),
    }
    # "</" inside the JSON would end the script element early.
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return TEMPLATE.read_text(encoding="utf-8").replace("/*RECORDING_DATA*/null", blob, 1)


def write(folder: Path) -> Path:
    target = folder / PAGE
    target.write_text(page(folder), encoding="utf-8")
    return target
