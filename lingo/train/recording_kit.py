"""Recording kits: one folder per teacher, shared through Google Drive.

``make`` writes a kit folder, normally straight into the company's Google
Drive (for example ``G:\\My Drive\\Lingo recordings``)::

    lingo-recording-<teacher id>/
      record.html            the progress and recording page, locked to this kit
      READ ME FIRST.txt      the teacher's instructions
      kit.json               the kit's identity (kit id, teacher, script), and
                             the team's marks: consent, studio bookings
      script.json            the lines to read
      emotion-clips.json     the 8 emotion clips to read
      audio/                 voice lines land here: l001.wav, l002.wav, ...
      emotion/               emotion clips land here: neutral.wav, ...
      progress.json          every step's progress (lingo.train.kit_progress)

The folder is shared with the teacher, who records from it on any laptop with
Chrome or Edge; Google Drive brings every kept take back. The page refuses a
folder that isn't its own kit, and tags each take with the kit and line id
(``lingo.train.dataset.recording_tag``), so the training check and the
recording sheet catch a file that was renamed or copied into another kit.

The returned folder is a normal dataset folder: add ``speaker.json`` (its
consent ``file`` may be an absolute path to the restricted consent folder) and
train on it as docs/lingo/voice-training.md describes.

    uv run --no-sync python -m lingo.train.recording_kit priya --teacher "Priya Sharma" --out "G:\\My Drive\\Lingo recordings"
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import secrets
import shutil
import sys
from pathlib import Path

from lingo.train import dataset, kit_progress, recording_sheet

TEACHER_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
README = "READ ME FIRST.txt"
FORMAT = "lingo-recording-kit"


class KitError(ValueError):
    pass


def folder_name(teacher_id: str) -> str:
    return f"lingo-recording-{teacher_id}"


def readme(teacher: str, folder: str, lines: int) -> str:
    return f"""Lingo voice recording: read me first
=====================================

Hello {teacher},

Thank you for recording for Lingo. This folder is your recording kit: 8
emotion clips and {lines} lines to read at home, plus your progress in every
step, including the studio days. Everything you record is saved in this
folder, and Google Drive sends it to the Lingo team automatically.

Recording opens once the Lingo team has your signed consent form.

WHAT YOU NEED
- A laptop with Google Chrome or Microsoft Edge.
- Google Drive for desktop (Google's free app), signed in with the Google
  account this folder was shared with.
- A USB or headset microphone if you have one, and a quiet room.

ONE-TIME SETUP
0. If Google Drive for desktop isn't installed: download it from
   https://www.google.com/drive/download/, install it and sign in. A "G:"
   drive appears on Windows ("Google Drive" in Finder on a Mac).
1. On drive.google.com, find "{folder}" under "Shared with me".
   Right-click it > Organize > Add shortcut > My Drive.
2. On your laptop, open Google Drive (the G: drive on Windows, "Google Drive"
   in Finder on a Mac) and go to My Drive > {folder}.
3. Right-click the folder > Offline access > Available offline, so recording
   also works without internet.

EACH SESSION
1. Open record.html in this folder with Chrome or Edge. (If it opens in another
   browser: right-click > Open with > Google Chrome or Microsoft Edge.)
2. Click "Choose folder" and choose this folder ({folder}).
   Next time, click "Use the last folder".
3. Your progress page shows every step in %, and "Next for you". Click
   "Record emotion clips" (do these first) or "Record voice lines".
4. Click "Turn on microphone", then "Allow".
5. Read the line on the screen in its feeling and strength:
     Space  start / stop recording
     P      listen to the take
     Enter  keep it and go to the next line
6. Stop whenever you like: kept takes are already saved. Next time, click
   "Next not recorded" to continue. "Progress" takes you back to your
   progress page.

GOOD RECORDINGS
- Quiet room: no fan, AC, TV or traffic. Curtains and soft furniture help.
- Same room, same microphone and same distance every session.
- Act each line in its feeling. Leave a short silence before and after.
- If the page says "Too loud", move back a little and record again.
- Take a break every 30 minutes, and drink water.

PLEASE DON'T
- move, rename or delete files in the "audio" or "emotion" folder;
- edit kit.json or progress.json: the Lingo team keeps them up to date;
- share this folder with anyone else: it holds your voice.

If something doesn't work, contact the person who shared this folder with you.
"""


def make(teacher_id: str, teacher: str, out: Path, *, script: Path | None = None) -> Path:
    """Create the kit folder under ``out``, or refresh an existing kit's page and guide.

    Refreshing never touches ``audio/``, ``emotion/``, ``kit.json``, ``script.json`` or
    ``emotion-clips.json``.
    """
    if not TEACHER_ID.fullmatch(teacher_id):
        raise KitError("The teacher id is lowercase letters, digits and hyphens, for example priya or teacher-2.")
    teacher = teacher.strip()
    if not teacher:
        raise KitError("Give the teacher's name; the page and the guide greet them with it.")
    folder = Path(out) / folder_name(teacher_id)
    existing = dataset.kit_id(folder)
    if folder.exists() and existing is None and any(folder.iterdir()):
        raise KitError(f"{folder} already exists and is not a recording kit; choose another --out.")
    (folder / "audio").mkdir(parents=True, exist_ok=True)
    (folder / kit_progress.CLIPS_DIR).mkdir(exist_ok=True)
    if not (folder / "script.json").is_file():
        shutil.copyfile(script or recording_sheet.KIT / "script.json", folder / "script.json")
    if not (folder / kit_progress.CLIPS_FILE).is_file():
        shutil.copyfile(recording_sheet.KIT / kit_progress.CLIPS_FILE, folder / kit_progress.CLIPS_FILE)
    document = json.loads((folder / "script.json").read_text(encoding="utf-8"))
    if existing is None:
        kit = {
            "format": FORMAT, "version": 1,
            "kit_id": f"{teacher_id}-{secrets.token_hex(4)}",
            "teacher_id": teacher_id, "teacher": teacher,
            "script_id": document.get("id", ""),
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        }
        (folder / dataset.KIT_FILE).write_text(json.dumps(kit, ensure_ascii=False, indent=2), encoding="utf-8")
    (folder / README).write_text(readme(teacher, folder.name, len(document["lines"])), encoding="utf-8")
    kit_progress.write(folder)  # progress.json, then record.html showing it
    return folder


def zip_kit(folder: Path) -> Path:
    """The kit as ``<folder>.zip`` next to it, for sending another way."""
    return Path(shutil.make_archive(str(folder), "zip", root_dir=folder.parent, base_dir=folder.name))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lingo.train.recording_kit",
                                     description="Make a teacher's recording kit folder (normally in Google Drive).")
    parser.add_argument("teacher_id", help="short id: lowercase letters, digits, hyphens (e.g. priya)")
    parser.add_argument("--teacher", required=True, help="the teacher's name, as the page greets them")
    parser.add_argument("--out", required=True, type=Path,
                        help="where the kit folder goes, e.g. \"G:\\My Drive\\Lingo recordings\"")
    parser.add_argument("--zip", action="store_true", help="also write a .zip of the kit next to it")
    args = parser.parse_args(argv)
    try:
        folder = make(args.teacher_id, args.teacher, args.out)
    except KitError as exc:
        print(exc, file=sys.stderr)
        return 1
    kit = json.loads((folder / dataset.KIT_FILE).read_text(encoding="utf-8"))
    print(f"{folder}\nKit {kit['kit_id']} for {kit['teacher']}. Share this folder with them on Google Drive (Editor).")
    if not kit_progress.consent_given(kit):
        print("Recording stays locked until you record their signed consent:\n"
              f"  python -m lingo.train.kit_progress mark \"{folder}\" consent signed --date YYYY-MM-DD")
    if args.zip:
        print(zip_kit(folder))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
