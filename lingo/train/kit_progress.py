"""Teacher progress: every recording step of a kit, with a percentage and what is next.

A teacher's recording kit (``lingo.train.recording_kit``) covers the whole
recording plan (docs/lingo/recordings-needed.md), not only the voice lines:

====================  ======  ==========================================
Step                  Where   Measured from
====================  ======  ==========================================
``consent``           team    ``kit.json`` ``consent`` (set with ``mark``)
``emotion_clips``     home    ``emotion/<emotion>.wav`` in the kit
``voice_set_1``       home    ``audio/l001.wav`` ... ``l160.wav``
``face_test``         studio  ``kit.json`` ``studio.face_test`` (``mark``)
``pilot``             studio  approved takes in the data folder, or ``mark``
``full_sessions``     studio  approved takes in the data folder, or ``mark``
``voice_sets_2_3``    home    ``audio/l161.wav`` ... ``l480.wav``
====================  ======  ==========================================

``refresh`` writes ``progress.json`` into every kit, which the kit's
``record.html`` shows the teacher as their progress page, and
``progress-overview.html`` and ``.csv`` next to the kits for the team. The
overview stays in the team's Drive folder: each kit is shared with its
teacher alone, so a teacher never sees another teacher's progress.

    uv run --no-sync python -m lingo.train.kit_progress refresh "G:\\My Drive\\Lingo recordings" --data D:\\Lingo\\data
    uv run --no-sync python -m lingo.train.kit_progress mark "G:\\My Drive\\Lingo recordings\\lingo-recording-priya" consent signed --date 2026-12-20
    uv run --no-sync python -m lingo.train.kit_progress mark ...\\lingo-recording-priya face_test booked --date 2027-01-05
    uv run --no-sync python -m lingo.train.kit_progress speaker ...\\lingo-recording-priya spk_001
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import html
import json
import re
import sys
from pathlib import Path

from lingo.train import dataset, recording_sheet

PROGRESS_FILE = "progress.json"
OVERVIEW = "progress-overview"
CLIPS_FILE = "emotion-clips.json"
CLIPS_DIR = "emotion"
#: An emotion clip the engines accept (lingo.tts.emotion_refs): 3-30 s; 8-10 s is the aim.
CLIP_SECONDS = (3.0, 30.0)
CLIP_AIM = (8.0, 10.0)

#: The steps in recording order. ``hours`` is the teacher's time for the step,
#: which weights it in the overall percentage.
STEPS = [
    {"id": "consent", "title": "Consent form", "where": "team", "hours": 0.0},
    {"id": "emotion_clips", "title": "8 emotion clips", "where": "home", "hours": 0.5},
    {"id": "voice_set_1", "title": "Voice set 1 (160 lines)", "where": "home", "hours": 1.5, "lines": (1, 160)},
    {"id": "face_test", "title": "Face test", "where": "studio", "hours": 1.0},
    {"id": "pilot", "title": "Pilot studio day", "where": "studio", "hours": 4.0, "phase": "pilot"},
    {"id": "full_sessions", "title": "Full studio sessions", "where": "studio", "hours": 9.0, "phase": "full"},
    {"id": "voice_sets_2_3", "title": "Voice sets 2 and 3 (320 lines)", "where": "home", "hours": 3.5,
     "lines": (161, 480)},
]
STEP_IDS = [step["id"] for step in STEPS]
STUDIO_STEPS = [step["id"] for step in STEPS if step["where"] == "studio"]
#: What the team can record against a step with ``mark``, and the share of the step it is worth.
MARKS = {
    "consent": {"signed": 1.0, "withdrawn": 0.0, "clear": 0.0},
    "face_test": {"booked": 0.0, "recorded": 0.5, "passed": 1.0, "failed": 0.0, "clear": 0.0},
    "pilot": {"booked": 0.0, "recorded": 0.5, "done": 1.0, "clear": 0.0},
    "full_sessions": {"booked": 0.0, "recorded": 0.5, "done": 1.0, "clear": 0.0},
}
SPEAKER_ID = re.compile(r"^spk_\d{3,}$")


class ProgressError(ValueError):
    pass


# ── Reading a kit ────────────────────────────────────────────────────────────

def _kit(folder: Path) -> dict:
    try:
        kit = json.loads((folder / dataset.KIT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProgressError(f"{folder} is not a recording kit (no readable kit.json: {exc}).") from exc
    if not isinstance(kit, dict) or not kit.get("kit_id"):
        raise ProgressError(f"{folder} is not a recording kit (kit.json has no kit_id).")
    return kit


def _write_kit(folder: Path, kit: dict) -> None:
    (folder / dataset.KIT_FILE).write_text(json.dumps(kit, ensure_ascii=False, indent=2), encoding="utf-8")


def clips(folder: Path | None = None) -> list[dict]:
    """The emotion clips to record: the kit's own list, else the repository's."""
    path = folder / CLIPS_FILE if folder is not None and (folder / CLIPS_FILE).is_file() \
        else recording_sheet.KIT / CLIPS_FILE
    return json.loads(path.read_text(encoding="utf-8"))["clips"]


def consent_given(kit: dict) -> bool:
    consent = kit.get("consent") or {}
    return bool(consent.get("signed")) and not consent.get("withdrawn")


# ── The steps ────────────────────────────────────────────────────────────────

def _line_number(line_id: str) -> int:
    return int(line_id[1:]) if line_id[1:].isdigit() else 0


def _home_lines(folder: Path, kit_id: str, first: int, last: int) -> tuple[dict, list[dict]]:
    document = json.loads((folder / "script.json").read_text(encoding="utf-8"))
    wanted = [line for line in document["lines"] if first <= _line_number(line["id"]) <= last]
    done, seconds, redo = 0, 0.0, []
    for line in wanted:
        path = folder / "audio" / f"{line['id']}.wav"
        if not path.is_file():
            continue
        status = dataset.recording_status(path, line["id"], kit_id)
        if status["state"] == "ok":
            done += 1
            seconds += status["seconds"]
            if status["message"]:
                redo.append({"id": line["id"], "kind": "line", "reason": status["message"], "optional": True})
        else:
            redo.append({"id": line["id"], "kind": "line", "reason": status["message"], "optional": False})
    return {"done": done, "total": len(wanted), "minutes": round(seconds / 60, 1)}, redo


def _emotion_clips(folder: Path, kit_id: str) -> tuple[dict, list[dict]]:
    wanted = clips(folder)
    done, redo = 0, []
    for clip in wanted:
        path = folder / CLIPS_DIR / f"{clip['id']}.wav"
        if not path.is_file():
            continue
        status = dataset.recording_status(path, clip["id"], kit_id, seconds_range=CLIP_SECONDS, tag_key="clip")
        if status["state"] == "ok":
            done += 1
            if status["message"]:
                redo.append({"id": clip["id"], "kind": "clip", "reason": status["message"], "optional": True})
        else:
            reason = (f"{status['seconds']:.1f} s: a clip must be {CLIP_SECONDS[0]:g}-{CLIP_SECONDS[1]:g} s "
                      f"(aim for {CLIP_AIM[0]:g}-{CLIP_AIM[1]:g} s)." if status["state"] == "length"
                      else status["message"])
            redo.append({"id": clip["id"], "kind": "clip", "reason": reason, "optional": False})
    return {"done": done, "total": len(wanted)}, redo


def _studio_coverage(data_root: Path, speaker: str, phase: str) -> dict:
    """Approved minutes of ``speaker`` against ``phase``'s targets (lingo.validate.coverage)."""
    from lingo.core import taxonomy
    from lingo.validate import coverage
    from lingo.validate.layout import open_root

    goal = coverage.targets()["phases"][phase]
    have = coverage.report(open_root(data_root), phase)["approved"]["speakers"].get(
        speaker, {"minutes": 0.0, "emotions": {}})
    short = {e: round(goal["minutes_per_emotion"] - have["emotions"].get(e, 0.0), 1) for e in taxonomy.emotion_ids()
             if have["emotions"].get(e, 0.0) < goal["minutes_per_emotion"]}
    minutes_share = min(1.0, have["minutes"] / goal["minutes_per_speaker"])
    emotion_share = sum(min(1.0, have["emotions"].get(e, 0.0) / goal["minutes_per_emotion"])
                        for e in taxonomy.emotion_ids()) / len(taxonomy.emotion_ids())
    return {"minutes": round(have["minutes"], 1), "target_minutes": goal["minutes_per_speaker"],
            "share": (minutes_share + emotion_share) / 2, "emotions_short": short}


def _studio_step(step: dict, kit: dict, data_root: Path | None) -> dict:
    mark = (kit.get("studio") or {}).get(step["id"]) or {}
    state = mark.get("state")
    out: dict = {"mark": state, "date": mark.get("date"), "note": mark.get("note", "")}
    share = MARKS[step["id"]].get(state, 0.0)
    speaker = kit.get("speaker")
    if step.get("phase") and data_root is not None and speaker and state != "done":
        measured = _studio_coverage(data_root, speaker, step["phase"])
        out.update({k: measured[k] for k in ("minutes", "target_minutes", "emotions_short")})
        share = max(share, measured["share"])
    out["share"] = share
    return out


def _state(share: float, *, started: bool) -> str:
    return "done" if share >= 1.0 else "in_progress" if share > 0 or started else "not_started"


def compute(folder: Path, data_root: Path | None = None, *, today: dt.date | None = None) -> dict:
    """Every step of ``folder``'s kit, with its percentage, and the teacher's next steps."""
    folder = Path(folder)
    kit = _kit(folder)
    steps, redo = [], []
    for step in STEPS:
        entry = {"id": step["id"], "title": step["title"], "where": step["where"], "hours": step["hours"]}
        if step["id"] == "consent":
            consent = kit.get("consent") or {}
            entry.update(share=1.0 if consent_given(kit) else 0.0, date=consent.get("signed"),
                         withdrawn=consent.get("withdrawn"))
        elif step["id"] == "emotion_clips":
            counts, flagged = _emotion_clips(folder, kit["kit_id"])
            redo += flagged
            entry.update(counts, share=counts["done"] / counts["total"] if counts["total"] else 0.0)
        elif "lines" in step:
            counts, flagged = _home_lines(folder, kit["kit_id"], *step["lines"])
            redo += flagged
            entry.update(counts, share=counts["done"] / counts["total"] if counts["total"] else 0.0)
        else:
            entry.update(_studio_step(step, kit, data_root))
        if entry.get("total") == 0:
            entry["hours"] = 0.0  # nothing to record in this kit: it doesn't weigh on the whole
        entry["percent"] = round(100 * entry.pop("share"))
        entry["state"] = _state(entry["percent"] / 100, started=bool(entry.get("mark") or entry.get("done")))
        steps.append(entry)
    weight = sum(s["hours"] for s in steps)
    overall = round(sum(s["hours"] * s["percent"] for s in steps) / weight) if weight else 0
    return {
        "format": "lingo-kit-progress", "version": 1,
        "kit_id": kit["kit_id"], "teacher": kit.get("teacher", ""),
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "consent": consent_given(kit), "overall": overall,
        "steps": steps, "redo": redo,
        "next": next_steps(steps, redo, today or dt.date.today()),
    }


def next_steps(steps: list[dict], redo: list[dict], today: dt.date) -> list[str]:
    """What the teacher does next, most urgent first, in plain words."""
    by_id = {s["id"]: s for s in steps}
    consent = by_id["consent"]
    if consent.get("withdrawn"):
        return ["You withdrew your consent, so nothing more is recorded. Thank you for your help."]
    if consent["percent"] < 100:
        return ["Read and sign the consent form with the Lingo team. Recording opens once they have it."]
    out = []
    needed = [r for r in redo if not r["optional"]]
    if needed:
        out.append(f"Re-record {len(needed)} take{'s' if len(needed) != 1 else ''} the team marked "
                   "(listed on your progress page).")
    home = [by_id[i] for i in ("emotion_clips", "voice_set_1")] + [by_id["voice_sets_2_3"]]
    for step in home:
        if step["total"] and step["percent"] < 100:
            left = step["total"] - step["done"]
            out.append(f"At home: record {step['title'].lower()}: {left} of {step['total']} still to record.")
            break
    for step_id in STUDIO_STEPS:
        step = by_id[step_id]
        if step["percent"] >= 100:
            continue
        if step.get("mark") == "booked" and step.get("date"):
            when = step["date"]
            try:
                if dt.date.fromisoformat(when) < today:
                    break  # a past booking: the team updates it
            except ValueError:
                pass
            out.append(f"In the studio: {step['title'].lower()} on {when}.")
        elif step.get("mark") == "failed":
            out.append(f"In the studio: the {step['title'].lower()} is repeated; the team will book a new date.")
        elif step.get("mark") == "recorded":
            out.append(f"In the studio: the team is checking your {step['title'].lower()} recordings.")
        else:
            out.append(f"In the studio: the team will book your {step['title'].lower()} with you.")
        break
    return out or ["Everything is recorded. Thank you!"]


# ── Writing ──────────────────────────────────────────────────────────────────

def write(folder: Path, data_root: Path | None = None) -> dict:
    """Write ``progress.json`` into the kit and refresh its page so both show the same state."""
    from lingo.train import recording_page

    progress = compute(folder, data_root)
    (Path(folder) / PROGRESS_FILE).write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
    recording_page.write(Path(folder))
    return progress


def kits(root: Path) -> list[Path]:
    return sorted(p for p in Path(root).glob("lingo-recording-*") if p.is_dir() and dataset.kit_id(p))


def overview_rows(progresses: list[dict]) -> list[list[str]]:
    header = ["Teacher", "Kit", "Overall %", *[s["title"] + " %" for s in STEPS], "Re-records", "Next"]
    rows = [header]
    for p in progresses:
        rows.append([p["teacher"], p["kit_id"], str(p["overall"]), *[str(s["percent"]) for s in p["steps"]],
                     str(sum(1 for r in p["redo"] if not r["optional"])), " / ".join(p["next"])])
    return rows


def overview_html(progresses: list[dict]) -> str:
    def cell(value: int) -> str:
        tone = "done" if value >= 100 else "some" if value > 0 else "none"
        return f'<td class="{tone}"><span style="--p:{value}%">{value}%</span></td>'

    head = "".join(f"<th>{html.escape(s['title'])}</th>" for s in STEPS)
    body = "".join(
        f"<tr><th>{html.escape(p['teacher'] or p['kit_id'])}</th>{cell(p['overall'])}"
        + "".join(cell(s["percent"]) for s in p["steps"])
        + f"<td>{html.escape(' / '.join(p['next']))}</td></tr>"
        for p in progresses)
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Lingo recording progress</title>
<style>
 body {{ font: 15px/1.45 system-ui, "Segoe UI", "Noto Sans", "Noto Sans Devanagari", sans-serif; margin: 24px; color: #1d232b; }}
 table {{ border-collapse: collapse; }} th, td {{ border: 1px solid #d9dee5; padding: 6px 10px; text-align: left; vertical-align: top; }}
 thead th {{ background: #f4f6f8; font-size: .9rem; }} td span {{ display: block; min-width: 4.5em;
   background: linear-gradient(90deg, var(--bar) var(--p), transparent var(--p)); padding: 1px 4px; border-radius: 3px; }}
 td.done {{ --bar: #cfe8d9; }} td.some {{ --bar: #d6e2fa; }} td.none {{ --bar: transparent; color: #5b6573; }}
</style></head><body>
<h1>Lingo recording progress</h1>
<p>Refreshed {stamp}. Each kit's own page shows its teacher the same numbers.</p>
<table><thead><tr><th>Teacher</th><th>Overall</th>{head}<th>Next</th></tr></thead><tbody>{body}</tbody></table>
</body></html>
"""


def refresh(root: Path, data_root: Path | None = None) -> list[dict]:
    root = Path(root)
    progresses = [write(folder, data_root) for folder in kits(root)]
    with (root / f"{OVERVIEW}.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        csv.writer(handle).writerows(overview_rows(progresses))
    (root / f"{OVERVIEW}.html").write_text(overview_html(progresses), encoding="utf-8")
    return progresses


def mark(folder: Path, step: str, state: str, *, date: str | None = None, note: str = "") -> dict:
    """Record a team-side fact about a kit: consent, or a studio step's booking and result."""
    folder = Path(folder)
    kit = _kit(folder)
    if step not in MARKS:
        raise ProgressError(f"Only these steps are marked by the team: {', '.join(MARKS)}.")
    if state not in MARKS[step]:
        raise ProgressError(f"{step} can be marked: {', '.join(MARKS[step])}.")
    if date is not None:
        try:
            dt.date.fromisoformat(date)
        except ValueError as exc:
            raise ProgressError(f"{date!r} is not a date (YYYY-MM-DD).") from exc
    if step == "consent":
        consent = dict(kit.get("consent") or {})
        if state == "clear":
            consent = {}
        elif state == "signed":
            if not date:
                raise ProgressError("Give the signing date: --date YYYY-MM-DD.")
            consent = {"signed": date}
        else:
            consent["withdrawn"] = date or dt.date.today().isoformat()
        if consent:
            kit["consent"] = consent
        else:
            kit.pop("consent", None)
    else:
        if state == "booked" and not date:
            raise ProgressError("Give the booked date: --date YYYY-MM-DD.")
        studio = dict(kit.get("studio") or {})
        if state == "clear":
            studio.pop(step, None)
        else:
            studio[step] = {k: v for k, v in {"state": state, "date": date, "note": note}.items() if v}
        kit["studio"] = studio
    _write_kit(folder, kit)
    return kit


def link_speaker(folder: Path, speaker: str) -> dict:
    """Tie the kit to its speaker in the data folder, so studio takes count toward its steps."""
    if not SPEAKER_ID.fullmatch(speaker):
        raise ProgressError("A speaker id looks like spk_001.")
    folder = Path(folder)
    kit = _kit(folder)
    kit["speaker"] = speaker
    _write_kit(folder, kit)
    return kit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lingo.train.kit_progress",
                                     description="Track every teacher's recording steps.")
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("refresh", help="refresh every kit's progress and the team overview")
    one.add_argument("root", type=Path, help='the folder holding the kits, e.g. "G:\\My Drive\\Lingo recordings"')
    one.add_argument("--data", type=Path, help="the data folder with the studio takes (counts approved takes)")
    two = sub.add_parser("mark", help="record consent, or a studio step's booking or result")
    two.add_argument("kit", type=Path)
    two.add_argument("step", choices=list(MARKS))
    two.add_argument("state")
    two.add_argument("--date", help="YYYY-MM-DD: the signing or booked date")
    two.add_argument("--note", default="", help="a short note the teacher sees")
    two.add_argument("--data", type=Path, help="the data folder, as for refresh")
    three = sub.add_parser("speaker", help="tie a kit to its speaker id in the data folder")
    three.add_argument("kit", type=Path)
    three.add_argument("speaker")
    args = parser.parse_args(argv)
    try:
        if getattr(args, "data", None) is not None and not args.data.is_dir():
            raise ProgressError(f"The data folder {args.data} doesn't exist.")
        if args.command == "refresh":
            progresses = refresh(args.root, args.data)
            for p in progresses:
                print(f"{p['teacher'] or p['kit_id']}: {p['overall']}%  next: {p['next'][0]}")
            print(Path(args.root) / f"{OVERVIEW}.html")
            if not progresses:
                print(f"No kits found in {args.root}.", file=sys.stderr)
        elif args.command == "mark":
            mark(args.kit, args.step, args.state, date=args.date, note=args.note)
            print(write(args.kit, args.data)["next"][0])
        else:
            link_speaker(args.kit, args.speaker)
            print(f"{args.kit} counts studio takes of {args.speaker}.")
    except ProgressError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
