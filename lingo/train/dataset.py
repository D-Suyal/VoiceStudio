"""Training datasets: a folder of recorded, consented lines.

    <dataset>/
        speaker.json            the speaker and their consent (speaker.schema.json)
        script.json             the recorded lines: id, text, emotion, intensity
        audio/<line_id>.wav     one recording per line

``check`` reports every problem before any GPU time is spent. ``write_manifests``
turns the lines that passed into the trainer's JSONL files. Each line's text is
what the engine reads at generation time, with its emotion as the engine's
written direction, so the trained voice learns what each emotion sounds like.

Until the recording pipeline (Tracks 4-5) exists, the folder is made by hand
from the recording kit (docs/lingo/voice-training.md); later the pipeline
writes the same layout.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from lingo.core import schemas
from lingo.tts import emotion as emotion_map
from lingo.tts import runner
from lingo.tts import script as script_mod

#: What the speaker's signed consent must cover before their voice is trained.
REQUIRED_CONSENT = ("voice", "model_training", "commercial_use_of_outputs")
MIN_LINE_S = 1.0
#: Longer lines risk running out of GPU memory and are dropped by the trainer.
MAX_LINE_S = 20.0
MIN_SAMPLE_RATE = 16_000
MIN_LINES = 20
MIN_TOTAL_MINUTES = 3.0
RECOMMENDED_MINUTES = 10.0
#: A sample this close to full scale counts as clipped.
CLIP_LEVEL = 0.999
#: Below this RMS (dBFS) a recording is treated as silent.
SILENCE_DBFS = -50.0
#: More clipped samples than this ask for a re-record.
MAX_CLIPPED_SAMPLES = 10
#: A recording kit's identity file (lingo.train.recording_kit).
KIT_FILE = "kit.json"
#: The recording page writes this tag into each take's WAV comment, so a file
#: that was renamed or copied into another teacher's kit is caught.
TAG_PREFIX = "lingo;"


def kit_id(folder: Path) -> str | None:
    """The recording kit ``folder`` came from, if it is one."""
    try:
        return json.loads((Path(folder) / KIT_FILE).read_text(encoding="utf-8")).get("kit_id") or None
    except (OSError, ValueError, AttributeError):
        return None


def recording_tag(path: Path) -> dict[str, str]:
    """The recording page's tag in a WAV comment: ``{"kit": ..., "line": ...}``, or empty."""
    import soundfile as sf

    try:
        with sf.SoundFile(str(path)) as handle:
            comment = handle.comment or ""
    except Exception:  # noqa: BLE001 — an unreadable file is reported by recording_status
        return {}
    if not comment.startswith(TAG_PREFIX):
        return {}
    return dict(part.split("=", 1) for part in comment[len(TAG_PREFIX):].split(";") if "=" in part)

Normalize = Callable[[str, str], str]


@dataclass(frozen=True)
class Recording:
    line: script_mod.Line
    path: Path
    seconds: float


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    usable: list[Recording] = field(default_factory=list)
    speaker: dict | None = None
    script: script_mod.Script | None = None

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def minutes(self) -> float:
        return sum(r.seconds for r in self.usable) / 60

    def minutes_per_emotion(self) -> dict[str, float]:
        totals: dict[str, float] = {}
        for rec in self.usable:
            totals[rec.line.emotion] = totals.get(rec.line.emotion, 0.0) + rec.seconds / 60
        return {k: round(v, 2) for k, v in sorted(totals.items())}

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "errors": self.errors,
            "warnings": self.warnings,
            "speaker_id": (self.speaker or {}).get("id"),
            "lines_usable": len(self.usable),
            "lines_total": len(self.script.lines) if self.script else 0,
            "minutes": round(self.minutes, 2),
            "minutes_per_emotion": self.minutes_per_emotion(),
        }


def _read_json(path: Path, report: Report) -> dict | None:
    if not path.is_file():
        report.errors.append(f"{path.name} is missing.")
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        report.errors.append(f"{path.name} is not readable JSON: {exc}")
        return None


def _check_speaker(folder: Path, report: Report) -> None:
    speaker = _read_json(folder / "speaker.json", report)
    if speaker is None:
        return
    problems = schemas.validate("speaker", speaker)
    if problems:
        report.errors.extend(f"speaker.json {p}" for p in problems)
        return
    report.speaker = speaker
    consent = speaker["consent"]
    missing = [c for c in REQUIRED_CONSENT if c not in consent["covers"]]
    if missing:
        report.errors.append(
            "The speaker's consent does not cover " + ", ".join(missing) + "; their voice can't be trained."
        )
    if consent.get("withdrawn"):
        report.errors.append(f"The speaker withdrew consent on {consent['withdrawn']}.")
    try:
        if dt.date.fromisoformat(consent["signed"]) > dt.date.today():
            report.errors.append("The consent signing date is in the future.")
    except ValueError:
        report.errors.append(f"Consent date {consent['signed']!r} is not a date (YYYY-MM-DD).")
    consent_file = Path(consent["file"])
    if not consent_file.is_absolute():
        consent_file = folder / consent_file
    if not consent_file.is_file():
        report.errors.append(f"The signed consent form {consent['file']!r} is not in the dataset folder.")


def recording_status(path: Path, line_id: str | None = None, kit: str | None = None, *,
                     seconds_range: tuple[float, float] = (MIN_LINE_S, MAX_LINE_S), tag_key: str = "line") -> dict:
    """One recording against the training rules: ``state`` is one of

    * ``ok``: used for training (``clipped`` may still ask for a re-record);
    * ``unreadable``, ``low_rate``, ``silent``: an error that blocks training;
    * ``wrong_line``, ``wrong_kit``: the recording page tagged this take for
      another line or another teacher's kit (a renamed or misplaced file);
    * ``length``: outside 1–20 s, so the line is skipped.

    ``message`` says what is wrong, without the line id. Emotion clips pass
    their own ``seconds_range`` and are tagged ``clip=`` instead of ``line=``.
    """
    import numpy as np
    import soundfile as sf

    try:
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
    except Exception as exc:  # noqa: BLE001 — any decode failure is the file's fault
        return {"state": "unreadable", "message": f"audio/{path.name} can't be read ({exc})."}
    seconds = len(audio) / rate if rate else 0.0
    status = {"seconds": seconds, "rate": rate, "clipped": 0}
    tag = recording_tag(path)
    if line_id and tag.get(tag_key) and tag[tag_key] != line_id:
        return {**status, "state": "wrong_line",
                "message": f"this take was recorded for {tag[tag_key]}, not {line_id}: the file was renamed."}
    if kit and tag.get("kit") and tag["kit"] != kit:
        return {**status, "state": "wrong_kit",
                "message": f"this take comes from another recording kit ({tag['kit']})."}
    if rate < MIN_SAMPLE_RATE:
        return {**status, "state": "low_rate", "message": f"sample rate {rate} Hz is below {MIN_SAMPLE_RATE} Hz."}
    shortest, longest = seconds_range
    if not shortest <= seconds <= longest:
        return {**status, "state": "length",
                "message": f"{seconds:.1f} s is outside {shortest:g}-{longest:g} s; the line is skipped."}
    mono = audio.mean(axis=1)
    rms = float(np.sqrt(np.mean(mono**2))) if len(mono) else 0.0
    if rms <= 0 or 20 * np.log10(rms) < SILENCE_DBFS:
        return {**status, "state": "silent", "message": "the recording is silent or nearly silent."}
    clipped = int(np.count_nonzero(np.abs(audio) >= CLIP_LEVEL))
    status["clipped"] = clipped
    message = f"{clipped} clipped samples; re-record it quieter if you can." if clipped > MAX_CLIPPED_SAMPLES else ""
    return {**status, "state": "ok", "message": message}


def _check_recording(line: script_mod.Line, path: Path, report: Report, kit: str | None = None) -> None:
    status = recording_status(path, line.id, kit)
    if status["state"] == "length":
        report.warnings.append(f"{line.id}: {status['message']}")
        return
    if status["state"] != "ok":
        report.errors.append(f"{line.id}: {status['message']}")
        return
    if status["message"]:
        report.warnings.append(f"{line.id}: {status['message']}")
    report.usable.append(Recording(line, path, status["seconds"]))


def check(folder: Path) -> Report:
    """Everything that would make ``folder`` unfit to train on."""
    report = Report()
    folder = Path(folder)
    if not folder.is_dir():
        report.errors.append(f"{folder} is not a folder.")
        return report
    _check_speaker(folder, report)
    document = _read_json(folder / "script.json", report)
    if document is not None:
        found = script_mod.problems(document)
        if found:
            report.errors.extend(f"script.json {p}" for p in found)
        else:
            report.script = script_mod.parse(document)
    if report.script is None:
        return report
    audio_dir = folder / "audio"
    kit = kit_id(folder)
    known = set()
    for line in report.script.lines:
        known.add(line.id)
        path = audio_dir / f"{line.id}.wav"
        if not path.is_file():
            report.warnings.append(f"{line.id}: no recording (audio/{line.id}.wav); the line is skipped.")
            continue
        _check_recording(line, path, report, kit)
    if audio_dir.is_dir():
        extra = sorted(p.name for p in audio_dir.glob("*.wav") if p.stem not in known)
        if extra:
            report.warnings.append("Recordings not in script.json are ignored: " + ", ".join(extra[:10]))
    if len(report.usable) < MIN_LINES:
        report.errors.append(f"Only {len(report.usable)} usable lines; at least {MIN_LINES} are needed.")
    if report.minutes < MIN_TOTAL_MINUTES:
        report.errors.append(
            f"Only {report.minutes:.1f} minutes of usable audio; at least {MIN_TOTAL_MINUTES:g} are needed."
        )
    elif report.minutes < RECOMMENDED_MINUTES:
        report.warnings.append(
            f"{report.minutes:.1f} minutes of audio; {RECOMMENDED_MINUTES:g}+ gives a much better voice."
        )
    covered = {r.line.emotion for r in report.usable}
    from lingo.core import taxonomy

    absent = [e for e in taxonomy.emotion_ids() if e not in covered]
    if absent and report.usable:
        report.warnings.append("No recordings for: " + ", ".join(absent) + ". Those emotions won't be learned.")
    return report


def directions(engine: str) -> dict[str, dict[str, str]]:
    """Every emotion's written direction at each intensity, as training used it.

    An adapter's model card keeps this table, so generation always sends the
    exact words the adapter was trained on even if emotion_map changes later.
    """
    from lingo.core import taxonomy

    table: dict[str, dict[str, str]] = {}
    for emotion in taxonomy.emotion_ids():
        table[emotion] = {}
        for intensity in (1, 2, 3):
            table[emotion][str(intensity)] = emotion_map.for_engine(engine, emotion, intensity).direction
    return table


def training_text(engine: str, script: script_mod.Script, line: script_mod.Line, normalize: Normalize,
                  table: dict[str, dict[str, str]] | None = None) -> str:
    """What the engine reads for ``line``, as the trainer must see it.

    VoxCPM2 receives an emotion as a written direction in front of the text,
    ``(direction)text`` (engines.voxcpm2_subprocess.main.generation_kwargs);
    training on the same form teaches it what each direction sounds like in
    this speaker's voice.
    """
    spoken = runner.spoken_text(script, line, normalize)
    if table is not None:
        direction = table.get(line.emotion, {}).get(str(line.intensity), "")
    else:
        direction = emotion_map.for_engine(engine, line.emotion, line.intensity).direction
    return f"({direction}){spoken}" if direction else spoken


def _validation_ids(recordings: list[Recording]) -> set[str]:
    """About 5% of the lines (2-10), spread evenly, held out to pick the best step."""
    ordered = sorted(r.line.id for r in recordings)
    count = min(10, max(2, round(len(ordered) * 0.05)))
    step = len(ordered) / count
    return {ordered[int(i * step)] for i in range(count)}


#: Share of training lines given a reference clip of the same speaker, as the
#: VoxCPM guide advises (30-50%): the voice keeps working with a reference.
REF_SHARE = 0.4
#: Reference clips are chosen from lines this long.
REF_SECONDS = (3.0, 12.0)


def _references(train: list[Recording], share: float, seed: int) -> dict[str, Recording]:
    """For ``share`` of the lines, another line of the same emotion as its reference."""
    import random

    rng = random.Random(seed)
    pool = [r for r in train if REF_SECONDS[0] <= r.seconds <= REF_SECONDS[1]] or list(train)
    chosen = sorted(train, key=lambda r: r.line.id)
    rng.shuffle(chosen)
    refs: dict[str, Recording] = {}
    for rec in chosen[: round(len(chosen) * share)]:
        same = [r for r in pool if r.line.emotion == rec.line.emotion and r.line.id != rec.line.id]
        others = same or [r for r in pool if r.line.id != rec.line.id]
        if others:
            refs[rec.line.id] = rng.choice(sorted(others, key=lambda r: r.line.id))
    return refs


def write_manifests(report: Report, engine: str, out_dir: Path, normalize: Normalize, *,
                    recordings: list[Recording] | None = None, table: dict | None = None,
                    ref_share: float = REF_SHARE, seed: int = 42) -> dict:
    """Write ``train.jsonl`` and ``val.jsonl``; return their paths and a content hash.

    ``recordings`` defaults to the report's usable lines (the cleaned copies
    once ``lingo.train.clean`` has run). Training rows carry ``duration`` and,
    for ``ref_share`` of them, a ``ref_audio`` of the same speaker.
    """
    if not report.ok or report.script is None:
        raise ValueError("The dataset has errors; check it first.")
    recordings = list(report.usable if recordings is None else recordings)
    out_dir.mkdir(parents=True, exist_ok=True)
    held_out = _validation_ids(recordings)
    train = [r for r in recordings if r.line.id not in held_out]
    refs = _references(train, ref_share, seed)
    digest = hashlib.sha256()
    rows: dict[str, list[str]] = {"train": [], "val": []}
    for rec in sorted(recordings, key=lambda r: r.line.id):
        row = {"audio": str(rec.path.resolve()),
               "text": training_text(engine, report.script, rec.line, normalize, table),
               "duration": round(rec.seconds, 3)}
        split = "val" if rec.line.id in held_out else "train"
        ref = refs.get(rec.line.id) if split == "train" else None
        if split == "train" and refs:
            row["ref_audio"] = str(ref.path.resolve()) if ref else None
            row["ref_duration"] = round(ref.seconds, 3) if ref else None
        rows[split].append(json.dumps(row, ensure_ascii=False))
        # The hash names lines, not paths, so the same data hashes the same in every run folder.
        digest.update(json.dumps({**row, "audio": rec.line.id, "ref_audio": ref.line.id if ref else None,
                                  "split": split}, ensure_ascii=False).encode("utf-8"))
        digest.update(hashlib.sha256(rec.path.read_bytes()).digest())
    paths = {}
    for split, lines in rows.items():
        path = out_dir / f"{split}.jsonl"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        paths[split] = path
    return {
        "train": paths["train"],
        "val": paths["val"],
        "train_lines": len(rows["train"]),
        "val_lines": len(rows["val"]),
        "ref_lines": len(refs),
        "sha256": digest.hexdigest(),
    }
