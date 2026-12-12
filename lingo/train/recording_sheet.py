"""The recording sheet: every line of a voice dataset with its file and status.

``recording-sheet.csv`` sits in the dataset folder and opens in Excel or
LibreOffice. One row per line of the dataset's ``script.json``: what to read,
in which emotion and strength, the file name to save it as, a Play link once
the file exists, and whether the recording passes the training checks (the
same rules as ``POST /lingo/train/voxcpm2/check``, from
``lingo.train.dataset.recording_status``).

The same command writes ``record.html`` (``lingo.train.recording_page``),
the page that records each line straight into its file.

Run it again after recording to refresh the status columns. The "Notes"
column is kept between runs; everything else is rewritten from the folder.
A line's wording is changed in ``script.json``, not in the sheet.

    uv run --no-sync python -m lingo.train.recording_sheet D:\\Lingo\\datasets\\teacher1
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

from lingo.train import dataset, recording_page

KIT = Path(__file__).resolve().parents[2] / "docs" / "lingo" / "recording-kit"
SHEET = "recording-sheet.csv"
HEADER = ["ID", "Set", "Emotion", "Strength", "Line", "Save as", "Play", "Status", "Length (s)",
          "Problem", "Notes"]
STRENGTH = {1: "slightly", 2: "normal", 3: "strongly"}
#: The kit's three sets of 160 lines (l001-l160, l161-l320, l321-l480).
SET_SIZE = 160
STATUS = {
    "missing": "Not recorded",
    "ok": "Done",
    "clipped": "Done, but re-record if you can",
    "length": "Re-record: skipped",
    "unreadable": "Re-record: can't be read",
    "low_rate": "Re-record: sample rate too low",
    "silent": "Re-record: silent",
    "wrong_line": "Wrong file: renamed from another line",
    "wrong_kit": "Wrong file: from another teacher's kit",
}
#: Excel runs a cell starting with these as a formula; line text never should.
_FORMULA_START = ("=", "+", "-", "@")


def _text(value: str) -> str:
    return "'" + value if value.startswith(_FORMULA_START) else value


def _set_of(line_id: str) -> str:
    number = int(line_id[1:]) if line_id[1:].isdigit() else 0
    return str((number - 1) // SET_SIZE + 1) if 1 <= number <= 3 * SET_SIZE else "extra"


def prepare(folder: Path) -> list[str]:
    """Create the dataset's ``audio`` folder and copy the kit's script if missing."""
    made = []
    audio = folder / "audio"
    if not audio.is_dir():
        audio.mkdir(parents=True)
        made.append(str(audio))
    script = folder / "script.json"
    if not script.is_file():
        shutil.copyfile(KIT / "script.json", script)
        made.append(str(script))
    return made


def _old_notes(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.reader(handle))
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"{path.name} can't be read back ({exc}). In Excel, save it as "
                         "\"CSV UTF-8\"; or delete it to start a new sheet.") from exc
    if not rows or "Notes" not in rows[0] or "ID" not in rows[0]:
        return {}
    at_id, at_notes = rows[0].index("ID"), rows[0].index("Notes")
    return {row[at_id]: row[at_notes] for row in rows[1:] if len(row) > max(at_id, at_notes) and row[at_notes]}


def rows(folder: Path) -> tuple[list[list[str]], Counter]:
    """The sheet's rows for ``folder``, and how many lines are in each state."""
    document = json.loads((folder / "script.json").read_text(encoding="utf-8"))
    notes = _old_notes(folder / SHEET)
    kit = dataset.kit_id(folder)
    counts: Counter = Counter()
    out = [HEADER]
    for line in document["lines"]:
        path = folder / "audio" / f"{line['id']}.wav"
        if path.is_file():
            status = dataset.recording_status(path, line["id"], kit)
            state = "clipped" if status["state"] == "ok" and status["message"] else status["state"]
            if state in ("ok", "clipped"):
                counts["seconds"] += status["seconds"]
            seconds = f"{status['seconds']:.1f}" if "seconds" in status else ""
            play = f'=HYPERLINK("{path}","Play")'
            problem = status["message"]
        else:
            state, seconds, play, problem = "missing", "", "", ""
        counts[state] += 1
        out.append([line["id"], _set_of(line["id"]), line["emotion"],
                    STRENGTH.get(line.get("intensity"), str(line.get("intensity", ""))), _text(line["text"]),
                    f"audio\\{line['id']}.wav", play, STATUS[state], seconds, problem,
                    _text(notes.get(line["id"], ""))])
    return out, counts


def write(folder: Path) -> tuple[Path, Counter]:
    sheet, counts = rows(folder)
    target = folder / SHEET
    with target.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(sheet)
    return target, counts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lingo.train.recording_sheet",
                                     description="Make or refresh a voice dataset's recording sheet and recording page.")
    parser.add_argument("folder", type=Path, help="the dataset folder, for example D:\\Lingo\\datasets\\teacher1")
    args = parser.parse_args(argv)
    folder = args.folder.resolve()
    for made in prepare(folder):
        print(f"Created {made}")
    try:
        path, counts = write(folder)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(recording_page.write(folder))
    total = sum(counts[state] for state in STATUS)
    done = counts["ok"] + counts["clipped"]
    redo = total - done - counts["missing"]
    print(f"{path}\n{done} of {total} lines usable ({counts['seconds'] / 60:.1f} minutes), "
          f"{counts['missing']} not recorded, {redo} to re-record, {counts['clipped']} with clipping.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
