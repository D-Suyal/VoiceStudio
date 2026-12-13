"""Animate generated lines: ``uv run --no-sync python -m lingo.expression animate <folder> [--preview]``.

``<folder>`` is one generated line (``audio.wav`` + ``meta.json``, as the script
runner and the listening test write them) or a folder of such lines. Each line
gets ``face.json`` and ``emotion.json``, and with ``--preview`` a
``preview.html`` that plays the face with the audio in a browser.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lingo.expression", description="Lingo expression.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("animate")
    p.add_argument("folder", type=Path)
    p.add_argument("--preview", action="store_true")
    args = parser.parse_args(argv)

    backend = Path(__file__).resolve().parents[2] / "backend"
    if str(backend) not in sys.path:
        sys.path.insert(0, str(backend))
    import core.config  # noqa: F401  (the app's ffmpeg, data directory and models)

    from lingo.data import align
    from lingo.expression import animate
    from lingo.tts import hinglish

    folders = animate.line_folders(args.folder)
    if not folders:
        print(f"No generated lines (audio.wav + meta.json) in {args.folder}.")
        return 1
    try:
        aligner = align.Aligner()
    except align.AlignerUnavailable as exc:
        print(exc)
        return 1
    custom = hinglish._custom()
    failed = 0
    for folder in folders:
        try:
            result = animate.animate_line(folder, aligner, custom=custom, preview=args.preview)
        except (align.AlignError, ValueError, KeyError, OSError) as exc:
            print(f"{folder.name}: FAILED {exc}")
            failed += 1
            continue
        print(f"{result['line']}: {result['frames']} frames, {result['words']} words, stressed: "
              f"{', '.join(result['stressed']) or '-'}{' (question)' if result['question'] else ''}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
