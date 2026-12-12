"""GRPO for a voice that already has a fine-tuned adapter (Track 6.1, stage 2).

The trainer (``lingo/sidecars/train_voxcpm/grpo.py``) draws several takes of
each training line, this side scores them (words, sanity, the teacher's
prosody per emotion, voice, sound; ``lingo.eval.gate.advantages``) and the
trainer moves the adapter towards the better takes, held near where it
started by a KL penalty.

Two guards against GRPO's known failure on expressive speech, speech going
flat (arXiv 2509.18531): the reward includes matching the teacher's own pitch
and loudness movement for each emotion, and the result needs a passed blind
listening test (``lingo.eval.listening``) before it can be activated, on top
of the automatic gate against the adapter it started from.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

from lingo.eval import gate
from lingo.eval import scorers as scorers_mod
from lingo.train import dataset, gpu, registry, voxcpm_lora
from lingo.tts import runner

ENGINE = voxcpm_lora.ENGINE
TRAINER = voxcpm_lora.SIDECAR_DIR / "grpo.py"
#: Defaults; docs/lingo/voice-training.md explains each.
SETTINGS = {
    "steps": 120,
    "group_size": 4,
    "prompts_per_step": 2,
    "learning_rate": 1e-5,
    "weight_decay": 0.0,
    "beta": 0.04,
    "noise_level": 0.7,
    "window": 2,
    "sampling_steps": 10,
    "cfg_value": 2.0,
    "eval_every": 20,
    "max_grad_norm": 1.0,
    "seed": 42,
}


@dataclass(frozen=True)
class GrpoRequest:
    voice_id: str
    version: str
    steps: int | None = None


def prompts(report: dataset.Report, table: dict, normalize: dataset.Normalize) -> list[dict]:
    return [{"id": rec.line.id,
             "text": dataset.training_text(ENGINE, report.script, rec.line, normalize, table),
             "spoken": runner.spoken_text(report.script, rec.line, normalize),
             "emotion": rec.line.emotion} for rec in report.usable]


async def run(request: GrpoRequest, normalize: dataset.Normalize, free_gpu: voxcpm_lora.FreeGpu, *,
              python: Path | None = None, pretrained: Path | None = None,
              scorer: scorers_mod.Scorers | None = None) -> AsyncIterator[dict]:
    """Improve adapter ``version`` of ``voice_id``; register the result as a new version."""
    def fail(code: str, reason: str) -> dict:
        return {"type": "error", "error_code": code, "reason": reason}

    try:
        start = registry.card(ENGINE, request.voice_id, request.version)
        folder = registry.adapter_dir(ENGINE, request.voice_id, request.version)
    except registry.InvalidAdapter as exc:
        yield fail("lingo_adapter_invalid", str(exc))
        return
    if not (start.get("gate") or {}).get("passed"):
        yield fail("lingo_adapter_invalid", "GRPO starts from an adapter that passed its quality check.")
        return
    if not (folder / "voice.json").is_file() or not start.get("directions"):
        yield fail("lingo_adapter_invalid", "This adapter predates quality checks; train it again first.")
        return
    # The recordings are only read for their lines, but consent is checked again.
    report = dataset.check(Path(start["dataset"]["folder"]))
    if not report.ok:
        yield fail("lingo_dataset_invalid", "; ".join(report.errors))
        return
    holder = f"GRPO for voice {request.voice_id}"
    try:
        python = python or voxcpm_lora.trainer_python()
        pretrained = pretrained or voxcpm_lora.pretrained_path()
        scorer = scorer or voxcpm_lora.quality_scorer(normalize)
        gpu.claim(holder)
    except (voxcpm_lora.TrainingUnavailable, gpu.Busy) as exc:
        yield fail("lingo_training_unavailable", str(exc))
        return
    try:
        run_id, run_dir = voxcpm_lora.new_run_dir()
        yield {"type": "progress", "stage": "freeing_gpu", "pct": 0, "run_id": run_id}
        await free_gpu()
        table = start["directions"]
        lora = json.loads((folder / registry.CONFIG_FILE).read_text(encoding="utf-8"))["lora_config"]
        settings = {**SETTINGS, **({"steps": request.steps} if request.steps else {})}
        cfg = {
            **settings,
            "pretrained_path": str(pretrained),
            "adapter_dir": str(folder),
            "output_dir": str(run_dir / "checkpoints"),
            "stop_file": str(run_dir / "STOP"),
            "lora": lora,
            "prompts": prompts(report, table, normalize),
            "eval": {"dir": str(run_dir / "eval"), "lines": voxcpm_lora.eval_lines(table, normalize)},
        }
        (run_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        (run_dir / "voice.json").write_bytes((folder / "voice.json").read_bytes())
        parent = registry.adapter_id(ENGINE, request.voice_id, request.version)
        job = {
            "method": "grpo", "engine": ENGINE, "voice_id": request.voice_id, "script": TRAINER.name,
            "baseline": "start", "listening_required": True, "parent": parent,
            "gate_against": f"the adapter it started from ({parent})",
            "speaker": start["speaker"], "dataset": start["dataset"], "directions": table,
            "training": {"lora": lora, "grpo": settings, "reward_weights": dict(gate.REWARD_WEIGHTS)},
        }
        (run_dir / "job.json").write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
        voice = voxcpm_lora.load_voice(run_dir / "voice.json")
        async for event in voxcpm_lora.train_and_register(run_id, run_dir, job, python, voice, scorer):
            yield event
    finally:
        gpu.release(holder)
        await asyncio.to_thread(scorer.release)

