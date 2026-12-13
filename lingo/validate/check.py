"""Run every validation on a data folder, and approve or reject takes (Track 5.1–5.7).

``validate`` reads only. ``approve`` and ``reject`` write the take's
``review.json`` and ``status`` (and ``approve`` its fresh ``qc.json``): a take is
approved only when nothing blocks it: its files and their cross-checks, its
speaker's consent, and its measured quality.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from lingo.validate import consent, crosscheck, labels, quality
from lingo.validate.layout import DataRoot, Take, open_root
from lingo.validate.report import Problem, Report


class NotApprovable(ValueError):
    def __init__(self, take: str, problems: list[Problem]):
        self.take, self.problems = take, problems
        super().__init__(f"{take} can't be approved: " + "; ".join(p.message for p in problems[:5]))


class UnknownTake(LookupError):
    pass


def validate(root: Path | str, *, measure: bool = False, verify_raw: bool = False) -> tuple[DataRoot, dict]:
    """Every check; with ``measure`` also each take's signal quality (not written), with
    ``verify_raw`` also every raw recording's checksum (slow on video).

    Approved takes must keep passing: their stored ``qc.json`` is checked
    (or re-measured with ``measure``).
    """
    data = open_root(root)
    if not data.root.is_dir():
        return data, {}
    crosscheck.check(data, verify_raw)
    consent.check(data)
    agreement = labels.check(data)
    for take in data.takes:
        if take.doc is None:
            continue
        if measure:
            quality.problems(data, take, quality.measure(data, take))
        elif take.doc["status"] == "approved":
            qc = data.load_json(take.path("qc"), "qc") if take.has("qc") else None
            if qc is None:
                data.report.error("qc.missing", take.path("qc"), "An approved take needs a passing qc.json.")
            elif not qc["pass"]:
                quality.problems(data, take, qc)
    return data, {"labels": agreement}


def find(data: DataRoot, take_id: str) -> Take:
    for take in data.takes:
        if take.doc is not None and take.id == take_id:
            return take
    raise UnknownTake(f"No take {take_id} in {data.root}.")


def blocking(data: DataRoot, take: Take) -> list[Problem]:
    """Errors that stop ``take`` from being approved: its own files, its speaker, session and script."""
    report = data.report
    prefixes = [report.where(take.folder)]
    doc = take.doc or {}
    if doc.get("speaker") in data.speaker_folders:
        prefixes.append(report.where(data.speaker_folders[doc["speaker"]]))
    if doc.get("session") in data.session_folders:
        prefixes.append(report.where(data.session_folders[doc["session"]] / "session.json"))
    if doc.get("script"):
        prefixes.append(f"scripts/{doc['script']}.json")
    found = []
    for prefix in prefixes:
        found += [p for p in report.about(prefix) if p.severity == "error" and p not in found]
    return found


def _today(today: dt.date | None) -> str:
    return (today or dt.date.today()).isoformat()


def _set_status(take: Take, status: str) -> None:
    doc = json.loads((take.folder / "take.json").read_text(encoding="utf-8"))
    doc["status"] = status
    (take.folder / "take.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")


def approve(root: Path | str, take_id: str, reviewer: str, notes: str = "",
            today: dt.date | None = None) -> dict:
    """Approve ``take_id`` if nothing blocks it; raises NotApprovable with the reasons."""
    if not reviewer.strip():
        raise ValueError("Name the reviewer.")
    data, _ = validate(root)
    take = find(data, take_id)
    crosscheck.verify_checksums(data, take)  # this take's raw files, always
    if take.doc["status"] not in ("labelled", "approved"):
        data.report.error("approval.status", take.folder / "take.json",
                          f"The take is {take.doc['status']}: label it (transcript and emotion reviewed) first.")
    qc = quality.write(data, take)
    quality.problems(data, take, qc)
    found = blocking(data, take)
    if found:
        raise NotApprovable(take_id, found)
    review = {"reviewer": reviewer.strip(), "date": _today(today), "decision": "approved"}
    if notes.strip():
        review["notes"] = notes.strip()
    (take.folder / "review.json").write_text(json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")
    _set_status(take, "approved")
    return {"take": take_id, "status": "approved", "review": review, "qc": qc}


def reject(root: Path | str, take_id: str, reviewer: str, notes: str, today: dt.date | None = None) -> dict:
    """Reject ``take_id`` with the reason; it never reaches a manifest."""
    if not reviewer.strip() or not notes.strip():
        raise ValueError("Name the reviewer and say why the take is rejected.")
    data = open_root(root)
    take = find(data, take_id)
    review = {"reviewer": reviewer.strip(), "date": _today(today), "decision": "rejected", "notes": notes.strip()}
    (take.folder / "review.json").write_text(json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")
    _set_status(take, "rejected")
    return {"take": take_id, "status": "rejected", "review": review}


def summary(data: DataRoot, extra: dict) -> dict:
    statuses: dict[str, int] = {}
    for take in data.takes:
        if take.doc is not None:
            statuses[take.doc["status"]] = statuses.get(take.doc["status"], 0) + 1
    return {**data.report.as_dict(), "root": str(data.root), "speakers": len(data.speakers),
            "sessions": len(data.sessions), "takes": len(data.takes), "statuses": statuses, **extra}


__all__ = ["NotApprovable", "Report", "UnknownTake", "approve", "blocking", "find", "reject", "summary", "validate"]
