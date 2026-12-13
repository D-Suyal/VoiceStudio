"""Coverage (plan Track 5.6): how much is recorded, per speaker, emotion and gesture?

Minutes come from the takes' audio and their emotion segments; gestures are
counted from ``gestures.json``. Everything is reported twice: over all takes,
and over approved takes only (what training can use). Targets are in
``coverage_targets.v1.json``, per recording phase.
"""

from __future__ import annotations

import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from lingo.core import taxonomy
from lingo.validate.crosscheck import audio_seconds
from lingo.validate.layout import DataRoot

TARGETS = Path(__file__).with_name("coverage_targets.v1.json")


@lru_cache(maxsize=1)
def targets() -> dict:
    return json.loads(TARGETS.read_text(encoding="utf-8"))


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _tally(data: DataRoot, approved_only: bool) -> dict:
    speakers: dict[str, dict] = defaultdict(lambda: {"minutes": 0.0, "takes": 0, "emotions": defaultdict(float)})
    emotions: dict[str, float] = defaultdict(float)
    gestures: dict[str, dict] = defaultdict(lambda: {"segments": 0, "seconds": 0.0})
    for take in data.takes:
        doc = take.doc
        if doc is None or (approved_only and doc["status"] != "approved") or doc["status"] == "rejected":
            continue
        speaker = speakers[doc["speaker"]]
        speaker["takes"] += 1
        seconds = audio_seconds(take.path("audio")) if take.has("audio") else doc.get("duration_s")
        speaker["minutes"] += (seconds or 0.0) / 60
        labels = _read(take.path("emotion")) if take.has("emotion") else None
        for segment in (labels or {}).get("segments", []):
            minutes = max(0.0, segment["end"] - segment["start"]) / 60
            emotions[segment["emotion"]] += minutes
            speaker["emotions"][segment["emotion"]] += minutes
        marks = _read(take.path("gestures")) if take.has("gestures") else None
        for segment in (marks or {}).get("segments", []):
            gestures[segment["type"]]["segments"] += 1
            gestures[segment["type"]]["seconds"] += max(0.0, segment["end"] - segment["start"])
    return {
        "speakers": {k: {"minutes": round(v["minutes"], 2), "takes": v["takes"],
                         "emotions": {e: round(m, 2) for e, m in v["emotions"].items()}} for k, v in speakers.items()},
        "emotions": {e: round(m, 2) for e, m in emotions.items()},
        "gestures": {g: {"segments": v["segments"], "seconds": round(v["seconds"], 1)} for g, v in gestures.items()},
    }


def report(data: DataRoot, phase: str = "pilot") -> dict:
    """Coverage of all takes and of approved takes, with the gaps against ``phase``'s targets."""
    goal = targets()["phases"][phase]
    every, approved = _tally(data, False), _tally(data, True)
    gaps = []
    for speaker in sorted(data.speakers):
        have = approved["speakers"].get(speaker, {"minutes": 0.0, "emotions": {}})
        if have["minutes"] < goal["minutes_per_speaker"]:
            gaps.append({"speaker": speaker, "what": "minutes", "have": have["minutes"],
                         "target": goal["minutes_per_speaker"]})
        for emotion in taxonomy.emotion_ids():
            minutes = have["emotions"].get(emotion, 0.0)
            if minutes < goal["minutes_per_emotion"]:
                gaps.append({"speaker": speaker, "what": f"emotion:{emotion}", "have": minutes,
                             "target": goal["minutes_per_emotion"]})
    for gesture in taxonomy.gesture_ids():
        count = approved["gestures"].get(gesture, {}).get("segments", 0)
        if count < goal["segments_per_gesture_type"]:
            gaps.append({"what": f"gesture:{gesture}", "have": count, "target": goal["segments_per_gesture_type"]})
    return {"phase": phase, "targets": goal, "all": every, "approved": approved, "gaps": gaps,
            "complete": not gaps}


def markdown(result: dict) -> str:
    goal = result["targets"]
    out = [f"# Coverage ({result['phase']} targets)", "",
           f"Targets per speaker: {goal['minutes_per_speaker']} minutes, {goal['minutes_per_emotion']} minutes per "
           f"emotion; {goal['segments_per_gesture_type']} segments per gesture type. Approved takes count.", "",
           "## Minutes per emotion", "", "| Emotion | Approved | All takes |", "|---|---|---|"]
    for emotion in taxonomy.emotion_ids():
        out.append(f"| {emotion} | {result['approved']['emotions'].get(emotion, 0):.1f} | "
                   f"{result['all']['emotions'].get(emotion, 0):.1f} |")
    out += ["", "## Speakers", "", "| Speaker | Approved minutes | All minutes | Takes |", "|---|---|---|---|"]
    for speaker, stats in sorted(result["all"]["speakers"].items()):
        approved = result["approved"]["speakers"].get(speaker, {"minutes": 0})
        out.append(f"| {speaker} | {approved['minutes']:.1f} | {stats['minutes']:.1f} | {stats['takes']} |")
    out += ["", "## Gestures", "", "| Type | Approved segments | All segments |", "|---|---|---|"]
    for gesture in taxonomy.gesture_ids():
        out.append(f"| {gesture} | {result['approved']['gestures'].get(gesture, {}).get('segments', 0)} | "
                   f"{result['all']['gestures'].get(gesture, {}).get('segments', 0)} |")
    out += ["", "## Still missing", ""]
    out += [f"- {g.get('speaker', 'all speakers')}: {g['what']} has {g['have']}, target {g['target']}"
            for g in result["gaps"]] or ["Nothing: every target is met."]
    return "\n".join(out) + "\n"
