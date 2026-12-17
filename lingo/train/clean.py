"""Cleaning recordings before training, and dropping the ones that would hurt.

What the VoxCPM fine-tuning guide and current data pipelines (Emilia-Pipe,
arXiv 2407.05361) do, applied to a studio dataset:

1. Trim silence: at most ``KEEP_LEAD_S`` before speech and ``KEEP_TRAIL_S``
   after it. Long trailing silence teaches a voice to never stop.
2. Level loudness to ``TARGET_LUFS`` (ITU-R BS.1770), peaks at most -1 dBFS.
3. With the quality checks installed, score every recording and leave out the
   ones that:
   * don't say their script line (Whisper transcript, ``MAX_ERROR_RATE``);
   * are noisy (DNSMOS overall below ``MIN_OVRL``, Emilia's threshold; a run
     may lower it, down to ``LOWEST_OVRL``, to test the pipeline on home
     recordings, and the run records the limit it used);
   * don't sound like the rest of the speaker's recordings
     (``MIN_SPEAKER_SIM`` to their average voice): a wrong file or a bad take.

Left-out lines are listed with the reason, so they can be re-recorded. The
originals are never changed; clean copies go to the run folder.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lingo.eval import scorers as scorers_mod
from lingo.eval import signal
from lingo.train import dataset
from lingo.tts import runner

KEEP_LEAD_S = 0.15
KEEP_TRAIL_S = 0.25
TARGET_LUFS = -20.0
PEAK_LIMIT = 10 ** (-1 / 20)  # -1 dBFS
MAX_ERROR_RATE = 0.25
MIN_OVRL = 3.0
#: The lowest noise limit a run may ask for: below it, room noise would be learned as the voice.
LOWEST_OVRL = 2.0
MIN_SPEAKER_SIM = 0.6
#: Above this share of left-out recordings the dataset itself is the problem.
MAX_EXCLUDED_SHARE = 0.4

Progress = Callable[[int, int], None]


@dataclass
class Cleaned:
    kept: list[dataset.Recording] = field(default_factory=list)
    excluded: dict[str, list[str]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    scores: dict[str, dict] = field(default_factory=dict)
    voice_embedding: np.ndarray | None = None
    prosody_targets: dict = field(default_factory=dict)
    checked: bool = False  # whether the model checks ran
    min_ovrl: float = MIN_OVRL  # the noise limit this run used

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def minutes(self) -> float:
        return sum(r.seconds for r in self.kept) / 60

    def as_dict(self) -> dict:
        return {
            "ok": self.ok, "checked": self.checked, "errors": self.errors, "warnings": self.warnings,
            "kept": len(self.kept), "minutes": round(self.minutes, 2), "min_dnsmos": self.min_ovrl,
            "excluded": self.excluded, "prosody_targets": self.prosody_targets,
        }


def tidy(audio: np.ndarray, rate: int) -> np.ndarray:
    """Trimmed and levelled copy of mono ``audio``."""
    bounds = signal.speech_bounds(signal.resample(audio, rate, signal.RATE))
    if bounds is not None:
        start = max(0, int((bounds[0] - KEEP_LEAD_S) * rate))
        end = min(len(audio), int((bounds[1] + KEEP_TRAIL_S) * rate))
        audio = audio[start:end]
    loudness = signal.loudness_lufs(audio, rate)
    if np.isfinite(loudness):
        audio = audio * (10 ** ((TARGET_LUFS - loudness) / 20))
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > PEAK_LIMIT:
        audio = audio * (PEAK_LIMIT / peak)
    return audio.astype(np.float32)


def _clean_copy(rec: dataset.Recording, out_dir: Path) -> dataset.Recording:
    import soundfile as sf

    audio, rate = sf.read(str(rec.path), dtype="float32", always_2d=True)
    tidied = tidy(audio.mean(axis=1), rate)
    target = out_dir / f"{rec.line.id}.wav"
    sf.write(str(target), tidied, rate, subtype="PCM_24")
    return dataset.Recording(rec.line, target, len(tidied) / rate)


def run(report: dataset.Report, out_dir: Path, normalize: dataset.Normalize,
        scorer: scorers_mod.Scorers | None = None, progress: Progress | None = None, *,
        min_ovrl: float = MIN_OVRL) -> Cleaned:
    """Clean every usable recording of ``report`` into ``out_dir``; check them with ``scorer``.

    ``min_ovrl`` is the DNSMOS limit below which a recording counts as noisy.
    """
    if not LOWEST_OVRL <= min_ovrl <= 5.0:
        raise ValueError(f"The noise limit must be between {LOWEST_OVRL} and 5.0.")
    out_dir.mkdir(parents=True, exist_ok=True)
    result = Cleaned(min_ovrl=min_ovrl)
    copies = []
    total = len(report.usable)
    for index, rec in enumerate(report.usable):
        copy = _clean_copy(rec, out_dir)
        if copy.seconds < dataset.MIN_LINE_S:
            result.excluded[rec.line.id] = ["too short after trimming silence"]
            continue
        copies.append(copy)
        if progress and scorer is None:
            progress(index + 1, total)
    if scorer is None:
        result.kept = copies
        result.warnings.append(
            "Quality checks aren't installed, so recordings were only trimmed and levelled, not checked.")
        return _finish(result, total)

    result.checked = True
    if min_ovrl < MIN_OVRL:
        result.warnings.append(
            f"The noise limit is lowered to DNSMOS {min_ovrl:g} for this run (normally {MIN_OVRL:g}). "
            "Use this for pipeline tests only: a teacher's voice needs recordings that pass the normal limit.")
    embeddings: dict[str, np.ndarray] = {}
    prosody: dict[str, list[dict]] = {}
    for index, copy in enumerate(copies):
        spoken = runner.spoken_text(report.script, copy.line, normalize)
        audio = signal.load(copy.path)
        score = scorer.score(copy.path, spoken, emotion=copy.line.emotion)
        embeddings[copy.line.id] = scorer.embed(audio)
        result.scores[copy.line.id] = score
        if progress:
            progress(index + 1, len(copies))
    voice = scorers_mod.centroid(list(embeddings.values())) if embeddings else None
    for copy in copies:
        score = result.scores[copy.line.id]
        reasons = []
        if score.get("cer", 1.0) > MAX_ERROR_RATE:
            reasons.append(f"doesn't match its script line (heard: {score.get('transcript', '')!r})")
        if (score.get("dnsmos") or {}).get("ovrl", 5.0) < min_ovrl:
            reasons.append(f"noisy (DNSMOS {score['dnsmos']['ovrl']:.2f} < {min_ovrl:g})")
        if voice is not None:
            sim = scorers_mod._cosine(embeddings[copy.line.id], voice)
            score["sim"] = round(sim, 4)
            if sim < MIN_SPEAKER_SIM:
                reasons.append(f"doesn't sound like the speaker's other recordings (similarity {sim:.2f})")
        if score.get("clipped", 0.0) > scorers_mod.MAX_CLIPPED:
            reasons.append("clipped")
        if reasons:
            result.excluded[copy.line.id] = reasons
        else:
            result.kept.append(copy)
            prosody.setdefault(copy.line.emotion, []).append(score.get("prosody", {}))
    result.voice_embedding = voice
    result.prosody_targets = signal.prosody_targets(prosody)
    return _finish(result, total)


def _finish(result: Cleaned, total: int) -> Cleaned:
    if total and len(result.excluded) / total > MAX_EXCLUDED_SHARE:
        result.errors.append(
            f"{len(result.excluded)} of {total} recordings failed the checks. Fix the cause (often room "
            "noise, a wrong script, or files under the wrong line id) and re-record them.")
    if len(result.kept) < dataset.MIN_LINES:
        result.errors.append(f"Only {len(result.kept)} recordings passed the checks; "
                             f"at least {dataset.MIN_LINES} are needed.")
    if result.minutes < dataset.MIN_TOTAL_MINUTES:
        result.errors.append(f"Only {result.minutes:.1f} minutes passed the checks; "
                             f"at least {dataset.MIN_TOTAL_MINUTES:g} are needed.")
    return result


def save(result: Cleaned, path: Path) -> None:
    body = {**result.as_dict(), "scores": result.scores}
    path.write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")
