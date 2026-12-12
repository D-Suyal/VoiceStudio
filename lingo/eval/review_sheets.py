"""Review spreadsheets for the listening-test lines and the English-word list.

A native Hindi speaker checks two CSV files in Excel or LibreOffice
(docs/lingo/listening-test.md § 3):

- ``lines.csv``: is each test line natural, correctly spelled, and in the right
  emotion, and are its numbers read correctly;
- ``words.csv``: the Devanagari spelling IndicF5 is given for each English word.

The files are UTF-8 with a byte-order mark, which Excel needs to show
Devanagari. :func:`apply_words` stores a returned ``words.csv`` as reviewed
custom spellings; returned line fixes are applied to the line set by hand,
because rewording a line is a judgement call.

Run from the repository root::

    uv run --no-sync python -m lingo.eval.review_sheets export <folder> [--all-words]
    uv run --no-sync python -m lingo.eval.review_sheets import-words <words.csv>
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Callable, Iterable
from functools import lru_cache
from pathlib import Path

from lingo.tts import hinglish

BAKEOFF_SET = Path(__file__).with_name("bakeoff_set.v1.json")
OK_WORDS = frozenset({"ok", "yes", "y", "haan", "✓", "✔"})

LINE_HEADER = [
    "ID", "Emotion", "Strength", "Kind of line", "Line", "How the numbers are read",
    "Natural? (write OK)", "Better version (if not OK)", "Emotion fits? (write OK)", "Notes",
]
WORD_HEADER = [
    "English word", "Hindi spelling", "Used in lines", "Spelling OK? (write OK)",
    "Correct spelling (if not OK)", "Notes",
]
_SOURCE_NOTE = {
    "letters": "Read letter by letter",
    "rules": "Not in the list yet: spelled by rules",
}
_STRENGTH = {1: "low", 2: "medium", 3: "high"}

Normalize = Callable[[str, str], str]


@lru_cache(maxsize=1)
def load_set() -> dict:
    return json.loads(BAKEOFF_SET.read_text(encoding="utf-8"))


def line_rows(data: dict, normalize: Normalize) -> list[list[str]]:
    """One row per test line; the number column is filled only where it changes the line."""
    tag_names = data["tag_names"]
    rows = [LINE_HEADER]
    for line in data["script"]["lines"]:
        spoken = normalize(line["text"], "hi")
        rows.append([
            line["id"], line["emotion"], _STRENGTH[line["intensity"]],
            ", ".join(tag_names[tag] for tag in data["tags"][line["id"]]),
            line["text"], spoken if spoken != line["text"] else "", "", "", "", "",
        ])
    return rows


def word_rows(lines: Iterable[dict], custom: dict[str, tuple[str, bool]] | None = None,
              *, all_words: bool = False) -> list[list[str]]:
    """One row per distinct English word in ``lines`` (plus the whole list with ``all_words``)."""
    custom = hinglish._custom() if custom is None else custom
    # Keyed by how the word is read: "A" in "option A" (a letter) and "a" in
    # "a recipe" (the article) are separate rows.
    used: dict[tuple[str, bool], dict] = {}
    for line in lines:
        for match in hinglish.LATIN_WORD.finditer(line["text"]):
            spelled = hinglish.spell_at(match, custom)
            letters = spelled["source"] == "letters"
            entry = used.setdefault((hinglish.key(spelled["word"]), letters), {
                "word": spelled["word"].upper() if letters else hinglish.key(spelled["word"]),
                "spell": spelled, "lines": []})
            if line["id"] not in entry["lines"]:
                entry["lines"].append(line["id"])
    if all_words:
        for item in hinglish.listing():
            used.setdefault((item["word"], False), {
                "word": item["word"], "spell": hinglish.spell(item["word"], custom), "lines": []})
    rows = [WORD_HEADER]
    for found in sorted(used):
        spelled = used[found]["spell"]
        rows.append([used[found]["word"], spelled["spelling"], " ".join(used[found]["lines"]),
                     "OK" if spelled["source"] == "custom" and spelled["reviewed"] else "", "",
                     _SOURCE_NOTE.get(spelled["source"], "")])
    return rows


def write_csv(path: Path, rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(rows)


def apply_words(path: Path, save: Callable[[str, str, bool], dict] = hinglish.save) -> dict:
    """Store every confirmed or corrected spelling of a returned ``words.csv``.

    A filled "Correct spelling" wins; otherwise a row marked OK confirms the
    spelling shown. Unmarked rows are left alone. Each bad row is reported with
    its spreadsheet row number and nothing else is skipped.
    """
    saved, problems = [], []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        if header[:len(WORD_HEADER)] != WORD_HEADER:
            raise ValueError(f"{path.name} is not a words sheet: the first row should be "
                             + ", ".join(WORD_HEADER))
        for number, row in enumerate(reader, start=2):
            row += [""] * (len(WORD_HEADER) - len(row))
            word, shown, _lines, ok, fixed = (cell.strip() for cell in row[:5])
            if not word or not (fixed or ok.lower() in OK_WORDS):
                continue
            try:
                saved.append(save(word, fixed or shown, True))
            except hinglish.InvalidWord as exc:
                problems.append({"row": number, "word": word, "problem": str(exc)})
    return {"saved": saved, "problems": problems}


def export(folder: Path, normalize: Normalize, *, all_words: bool = False) -> list[Path]:
    data = load_set()
    lines_csv, words_csv = folder / "lines.csv", folder / "words.csv"
    write_csv(lines_csv, line_rows(data, normalize))
    write_csv(words_csv, word_rows(data["script"]["lines"], all_words=all_words))
    return [lines_csv, words_csv]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lingo.eval.review_sheets",
                                     description="Review spreadsheets for a native Hindi speaker.")
    sub = parser.add_subparsers(dest="command", required=True)
    out = sub.add_parser("export", help="write lines.csv and words.csv")
    out.add_argument("folder", type=Path)
    out.add_argument("--all-words", action="store_true",
                     help="list every word of the word list, not only the test lines' words")
    back = sub.add_parser("import-words", help="store the spellings of a returned words.csv")
    back.add_argument("file", type=Path)
    args = parser.parse_args(argv)

    backend = Path(__file__).resolve().parents[2] / "backend"
    if str(backend) not in sys.path:
        sys.path.insert(0, str(backend))
    import core.config  # noqa: F401  (sets DATA_DIR, so lingo.db is the app's)

    if args.command == "export":
        from services.text_normalization import normalize_text

        for path in export(args.folder, normalize_text, all_words=args.all_words):
            print(path)
        return 0
    result = apply_words(args.file)
    print(f"Saved {len(result['saved'])} spellings.")
    for problem in result["problems"]:
        print(f"Row {problem['row']} ({problem['word']}): {problem['problem']}")
    return 1 if result["problems"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
