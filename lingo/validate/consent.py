"""The consent gate (plan Track 5.5): may this take be used at all?

A take can only be approved when its speaker's consent:

* covers everything the take holds and will be used for: ``voice``,
  ``model_training`` and ``commercial_use_of_outputs`` always; ``face`` when it
  has face data; ``body_motion`` when it has body data or camera video;
* was signed on or before the session date (nothing recorded before consent);
* has not been withdrawn;
* points at a signed release that exists. The release may live in the
  speaker's ``consent/`` folder or anywhere else (an absolute path to a
  restricted folder).
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from lingo.validate.layout import DataRoot, Take

ALWAYS = ("voice", "model_training", "commercial_use_of_outputs")


def needed(take: Take) -> list[str]:
    """What the take's speaker must have agreed to, given what the take holds."""
    scopes = list(ALWAYS)
    raw = (take.doc or {}).get("raw") or {}
    if take.has("face") or raw.get("face_csv") or raw.get("face_video"):
        scopes.append("face")
    if take.has("body") or take.has("body_points") or raw.get("cameras"):
        scopes.append("body_motion")
    return scopes


def _date(text: str | None) -> dt.date | None:
    try:
        return dt.date.fromisoformat(text) if text else None
    except ValueError:
        return None


def release_path(data: DataRoot, speaker_id: str) -> Path | None:
    speaker = data.speakers.get(speaker_id)
    if speaker is None:
        return None
    file = Path(speaker["consent"]["file"])
    return file if file.is_absolute() else data.speaker_folders[speaker_id] / file


def check_speakers(data: DataRoot) -> None:
    for speaker_id, speaker in data.speakers.items():
        path = data.speaker_folders[speaker_id] / "speaker.json"
        release = release_path(data, speaker_id)
        if release is None or not release.is_file():
            data.report.error("consent.release_missing", path,
                              f"The signed release {speaker['consent']['file']} is missing.")
        if speaker["consent"].get("withdrawn"):
            data.report.warning("consent.withdrawn", path,
                                f"Consent was withdrawn on {speaker['consent']['withdrawn']}: remove this speaker's data "
                                "(python -m lingo.validate withdraw).")


def check_take(data: DataRoot, take: Take) -> list[str]:
    """Consent problems of one take (also added to the report as errors)."""
    if take.doc is None:
        return []
    speaker = data.speakers.get(take.doc["speaker"])
    path = take.folder / "take.json"
    if speaker is None:
        return []  # reported by the cross-checks
    consent = speaker["consent"]
    found = []
    missing = [scope for scope in needed(take) if scope not in consent["covers"]]
    if missing:
        found.append(("consent.scope", f"{take.doc['speaker']}'s consent doesn't cover {', '.join(missing)}."))
    if consent.get("withdrawn"):
        found.append(("consent.withdrawn_take", f"{take.doc['speaker']} withdrew consent on {consent['withdrawn']}."))
    session = data.sessions.get(take.doc["session"])
    signed, recorded = _date(consent.get("signed")), _date((session or {}).get("date"))
    if signed and recorded and recorded < signed:
        found.append(("consent.after_recording",
                      f"Recorded on {recorded} but consent was signed on {signed}: nothing may be recorded before consent."))
    release = release_path(data, take.doc["speaker"])
    if release is None or not release.is_file():
        found.append(("consent.release_missing_take", f"{take.doc['speaker']}'s signed release is missing."))
    for code, message in found:
        data.report.error(code, path, message)
    return [message for _, message in found]


def check(data: DataRoot) -> None:
    check_speakers(data)
    for take in data.takes:
        check_take(data, take)
