"""Command line for data preparation: ``uv run --no-sync python -m lingo.data <command> ...``.

    sheet    <dump> [--force]           pair the devices' files into session-sheet.csv (+ session.json template)
    import   <dump> <root>              copy the dump's takes into the data folder (status: recorded)
    process  <root> [--take ID ...] [--again]
                                        sync, master audio, face import (status: processed)
    install-aligner                     download the word-timing model (accept its terms on huggingface.co first)
    align    <root> [--take ID ...]     word timings: derived/transcript.json and sentence clips
    library  <root>                     cut library gestures of approved takes into library/gestures/
    coverage-script <script.json ...> [--phase pilot|full] [--json]
                                        what the scripts cover, and the gaps
    coverage-script <script.json ...> --suggest --id scr_NNNN --out <folder> [--pool lines.csv] [--limit N]
                                        a new coverage script filling the gaps, and its review sheet
    demo     <dump> <root>              write a synthetic recording day and its data folder, to try this
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lingo.data", description="Lingo data preparation.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("sheet")
    p.add_argument("dump", type=Path)
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("import")
    p.add_argument("dump", type=Path)
    p.add_argument("root", type=Path)
    p = sub.add_parser("process")
    p.add_argument("root", type=Path)
    p.add_argument("--take", nargs="*", default=[])
    p.add_argument("--again", action="store_true", help="also takes that were processed before")
    sub.add_parser("install-aligner")
    p = sub.add_parser("align")
    p.add_argument("root", type=Path)
    p.add_argument("--take", nargs="*", default=[])
    p = sub.add_parser("library")
    p.add_argument("root", type=Path)
    p = sub.add_parser("coverage-script")
    p.add_argument("scripts", type=Path, nargs="*")
    p.add_argument("--phase", choices=["pilot", "full"], default="pilot")
    p.add_argument("--json", action="store_true")
    p.add_argument("--suggest", action="store_true")
    p.add_argument("--id", dest="script_id")
    p.add_argument("--out", type=Path)
    p.add_argument("--pool", type=Path)
    p.add_argument("--no-templates", action="store_true")
    p.add_argument("--limit", type=int, default=200)
    p = sub.add_parser("demo")
    p.add_argument("dump", type=Path)
    p.add_argument("root", type=Path)
    args = parser.parse_args(argv)

    backend = Path(__file__).resolve().parents[2] / "backend"
    if str(backend) not in sys.path:
        sys.path.insert(0, str(backend))
    import core.config  # noqa: F401  (the app's ffmpeg and data directory)

    from lingo.data import demo, ingest, library, process

    if args.command == "sheet":
        try:
            result = ingest.sheet(args.dump, force=args.force)
        except ingest.DumpError as exc:
            print(exc)
            return 1
        print(f"{result['sheet']}: {result['takes']} takes. Fill in each take's script and lines, "
              f"and session.json, then run import.")
        for warning in result["warnings"]:
            print(f"WARNING {warning}")
        return 0
    if args.command == "import":
        try:
            result = ingest.import_dump(args.dump, args.root)
        except ingest.DumpError as exc:
            print("Nothing was imported:")
            for problem in exc.problems:
                print(f"  {problem}")
            return 1
        print(f"{result['session']}: imported {', '.join(result['created']) or 'nothing new'}.")
        for skip in result["skipped"]:
            print(f"  sheet take {skip['take']} was already imported as {skip['already']}.")
        return 0
    if args.command == "process":
        result = process.process(args.root, tuple(args.take), again=args.again)
        for done in result["processed"]:
            print(f"{done['take']}: {done['status']} ({', '.join(done['steps'])}); "
                  f"sync error {done['max_error_ms']} ms")
        for failed in result["failed"]:
            print(f"{failed['take']}: FAILED {failed['reason']}")
        if not result["processed"] and not result["failed"]:
            print("No recorded takes to process (use --again to redo processed ones).")
        return 1 if result["failed"] else 0
    if args.command == "install-aligner":
        from lingo.data import align

        try:
            print(align.install())
        except align.AlignerUnavailable as exc:
            print(exc)
            return 1
        return 0
    if args.command == "align":
        return _align(args.root, tuple(args.take))
    if args.command == "library":
        print(json.dumps(library.cut(args.root), indent=2))
        return 0
    if args.command == "coverage-script":
        return _coverage_script(args)
    if args.command == "demo":
        result = demo.build(args.dump, args.root)
        print(f"Recording day: {result['dump']}\nData folder:   {result['root']}")
        return 0
    return 2


def _coverage_script(args) -> int:
    import re

    from lingo.data import coverage_script as cs
    from lingo.tts import script as script_mod
    from lingo.validate.crosscheck import check_gesture_cue
    from services.text_normalization import normalize_text

    scripts = []
    for path in args.scripts:
        doc = json.loads(path.read_text(encoding="utf-8"))
        scripts.append(doc.get("script", doc) if "lines" not in doc else doc)
    if not args.suggest:
        result = cs.analyze(scripts, normalize_text, args.phase)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        print(f"{result['lines']} lines; against the {args.phase} targets, {len(result['gaps'])} gaps:")
        for feature, missing in sorted(result["gaps"].items()):
            print(f"  {feature}: {missing} more (have {result['have'].get(feature, 0)} of {result['wanted'][feature]})")
        if result["unread_numbers"]:
            print("Numbers the Hindi reader leaves as digits: " + ", ".join(result["unread_numbers"]))
        if result["english_without_spelling"]:
            print("English words without a reviewed spelling: " + ", ".join(result["english_without_spelling"]))
        return 0
    if not args.script_id or not re.fullmatch(r"scr_\d{4,}", args.script_id) or not args.out:
        print("--suggest needs --id scr_NNNN and --out <folder>.")
        return 1
    pool = [] if args.no_templates else cs.template_lines()
    if args.pool:
        pool = cs.read_pool(args.pool) + pool  # the team's own lines first, on equal gain
    lines, left = cs.suggest(scripts, pool, normalize_text, phase=args.phase, limit=args.limit)
    if not lines:
        print("Nothing to add: the pool can't close any gap." if left else "Nothing to add: no gaps.")
        return 0
    document = cs.script_document(args.script_id, lines, f"Coverage ({args.phase}): suggested lines")
    problems = [str(p) for p in script_mod.problems(document)]
    gestures = __import__("lingo.core.taxonomy", fromlist=["load"]).load("gestures.v1")
    problems += [f"{line['id']}: {why}" for line in document["lines"]
                 if line.get("gesture_cue") and (why := check_gesture_cue(line["gesture_cue"], gestures))]
    if problems:
        print("The suggested script is invalid: " + "; ".join(problems))
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    script_path = args.out / f"{args.script_id}.json"
    script_path.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
    review = args.out / f"{args.script_id}-review.csv"
    cs.write_review(review, document, normalize_text)
    print(f"{script_path}: {len(lines)} lines\n{review}: for the native speaker")
    if left:
        print(f"Still missing after this script ({len(left)}): "
              + ", ".join(f"{k} {v}" for k, v in sorted(left.items())[:20]))
    return 0


def _align(root: Path, takes: tuple[str, ...]) -> int:
    from lingo.data import align
    from lingo.tts import hinglish
    from services.text_normalization import normalize_text

    try:
        aligner = align.Aligner()
    except align.AlignerUnavailable as exc:
        print(exc)
        return 1
    custom = hinglish._custom()
    failed = 0
    for path in sorted(Path(root).glob("sessions/*/takes/*/take.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if takes and doc["id"] not in takes:
            continue
        if not takes and doc.get("status") not in ("processed", "labelled"):
            continue
        try:
            result = align.align_take(path.parent, Path(root), aligner, normalize_text, custom=custom)
        except (align.AlignError, OSError, KeyError, ValueError) as exc:
            print(f"{doc['id']}: FAILED {exc}")
            failed += 1
            continue
        print(f"{result['take']}: {result['words']} words, mean confidence {result['mean_score']}"
              + (f"; check {', '.join(result['doubtful'][:10])}" if result["doubtful"] else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
