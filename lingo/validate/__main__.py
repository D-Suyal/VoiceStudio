"""Command line for data validation: ``uv run --no-sync python -m lingo.validate <command> ...``.

    check     <root> [--measure] [--raw] [--json]
                                                 every check; --measure also measures signal quality,
                                                 --raw also re-hashes every raw recording (slow)
    qc        <root> [--take tk_0001]            measure and write derived/qc.json
    coverage  <root> [--phase pilot|full] [--json]
    approve   <root> <take> --reviewer NAME [--notes TEXT]
    reject    <root> <take> --reviewer NAME --notes TEXT
    manifest  <root> [--hold-out scr_0007 ...]  build the next frozen manifest from approved takes
    verify    <root> <version>                   recompute a manifest's hashes
    withdraw  <root> <speaker> [--confirm]       without --confirm: only show what would be removed
    sample    <folder> [--break NAME]            write the synthetic sample folder (optionally broken)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _print_problems(result: dict) -> None:
    for problem in result["problems"]:
        print(f"{problem['severity'].upper():7} {problem['where'] or '.'}: {problem['message']} [{problem['code']}]")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lingo.validate", description="Lingo data validation.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("check")
    p.add_argument("root", type=Path)
    p.add_argument("--measure", action="store_true")
    p.add_argument("--raw", action="store_true")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("qc")
    p.add_argument("root", type=Path)
    p.add_argument("--take")
    p = sub.add_parser("coverage")
    p.add_argument("root", type=Path)
    p.add_argument("--phase", choices=["pilot", "full"], default="pilot")
    p.add_argument("--json", action="store_true")
    for name in ("approve", "reject"):
        p = sub.add_parser(name)
        p.add_argument("root", type=Path)
        p.add_argument("take")
        p.add_argument("--reviewer", required=True)
        p.add_argument("--notes", default="", required=name == "reject")
    p = sub.add_parser("manifest")
    p.add_argument("root", type=Path)
    p.add_argument("--hold-out", nargs="*", default=[])
    p = sub.add_parser("verify")
    p.add_argument("root", type=Path)
    p.add_argument("version")
    p = sub.add_parser("withdraw")
    p.add_argument("root", type=Path)
    p.add_argument("speaker")
    p.add_argument("--confirm", action="store_true")
    p = sub.add_parser("sample")
    p.add_argument("folder", type=Path)
    p.add_argument("--break", dest="broken")
    args = parser.parse_args(argv)

    backend = Path(__file__).resolve().parents[2] / "backend"
    if str(backend) not in sys.path:
        sys.path.insert(0, str(backend))

    from lingo.validate import check, coverage, manifests, quality, sample, withdrawal
    from lingo.validate.layout import open_root

    if args.command == "check":
        data, extra = check.validate(args.root, measure=args.measure, verify_raw=args.raw)
        result = check.summary(data, extra)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            _print_problems(result)
            labels = extra.get("labels", {})
            print(f"{result['takes']} takes {result['statuses']}: {result['errors']} errors, "
                  f"{result['warnings']} warnings. Emotion agreement (kappa): {labels.get('emotion_kappa')}.")
        return 0 if result["ok"] else 1
    if args.command == "qc":
        data = open_root(args.root)
        failed = 0
        for take in data.takes:
            if take.doc is None or (args.take and take.id != args.take):
                continue
            qc = quality.write(data, take)
            failed += not qc["pass"]
            bad = [f"{n}: {c.get('message')}" for n, c in qc["checks"].items() if not c["pass"]]
            print(f"{take.id}: {'pass' if qc['pass'] else 'FAIL ' + '; '.join(bad)}")
        return 1 if failed else 0
    if args.command == "coverage":
        result = coverage.report(open_root(args.root), args.phase)
        print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else coverage.markdown(result))
        return 0
    if args.command in ("approve", "reject"):
        try:
            if args.command == "approve":
                result = check.approve(args.root, args.take, args.reviewer, args.notes)
            else:
                result = check.reject(args.root, args.take, args.reviewer, args.notes)
        except check.NotApprovable as exc:
            print(f"{exc.take} can't be approved:")
            for problem in exc.problems:
                print(f"  {problem.where}: {problem.message} [{problem.code}]")
            return 1
        except (check.UnknownTake, ValueError) as exc:
            print(exc)
            return 1
        print(f"{result['take']}: {result['status']}")
        return 0
    if args.command == "manifest":
        try:
            result = manifests.build(args.root, held_out_scripts=tuple(args.hold_out))
        except manifests.ManifestError as exc:
            print(exc)
            return 1
        print(f"{result['version']}: {len(result['takes'])} takes, {result['counts']}, content hash {result['content_hash']}")
        return 0
    if args.command == "verify":
        result = manifests.verify(args.root, args.version)
        print(json.dumps(result, indent=2))
        return 0 if result["usable"] else 1
    if args.command == "withdraw":
        result = withdrawal.withdraw(args.root, args.speaker, confirm=args.confirm)
        print(json.dumps(result, indent=2))
        if not args.confirm:
            print("Nothing was deleted. Run again with --confirm to remove these recordings.")
        return 0
    if args.command == "sample":
        root = sample.build_broken(args.folder, args.broken) if args.broken else sample.build(args.folder)
        print(root)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
