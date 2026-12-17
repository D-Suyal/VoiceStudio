"""Training a VoxCPM2 LoRA adapter for one voice (Track 6.1).

One run, in order (docs/lingo/voice-training.md):

1. ``dataset.check``: consent, files and lengths, before any GPU time.
2. ``clean``: recordings trimmed and levelled; lines that don't say their
   script, are noisy, or don't sound like the speaker are left out.
3. Fine-tuning (``lingo/sidecars/train_voxcpm/train.py``, VoxCPM2's own venv)
   for up to ``TARGET_EPOCHS`` with a checkpoint after every epoch.
4. Before training and at every checkpoint the evaluation lines
   (``eval_set.v1.json``) are generated and scored here: words (Whisper),
   voice (WeSpeaker), sound (DNSMOS), the teacher's pitch and loudness
   movement per emotion. Training stops early when checkpoints stop
   improving.
5. The best checkpoint that is no worse than the untrained model cloning the
   voice from one of its recordings is registered (``registry``) with its
   scores. If none is, the best one is registered with a failed gate and
   can't be activated.

Runs live in ``<DATA_DIR>/lingo/train-runs/<run_id>/`` and can be resumed
after a crash (``resume``).
"""

from __future__ import annotations

import asyncio
import functools
import datetime as dt
import json
import os
import shutil
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from lingo.core import paths
from lingo.eval import scorers as scorers_mod
from lingo.train import clean, dataset, gpu, jobrun, registry
from lingo.tts import runner
from lingo.tts import script as script_mod

ENGINE = "voxcpm2"
SIDECAR_DIR = Path(__file__).resolve().parents[1] / "sidecars" / "train_voxcpm"
TRAINER = SIDECAR_DIR / "train.py"
EVAL_SET = Path(__file__).resolve().parent / "eval_set.v1.json"
#: Upstream's LoRA recipe (conf/voxcpm_v2/voxcpm_finetune_lora.yaml): rank 32
#: is the VoxCPM guide's choice for a speaker.
LORA = {"enable_lm": True, "enable_dit": True, "enable_proj": False, "r": 32, "alpha": 32, "dropout": 0.0}
BATCH_SIZE = 2
GRAD_ACCUM_STEPS = 8
#: Epochs trained at most. The guide finds 1-3 enough for one speaker and
#: warns that more starts ignoring the text; the emotion directions need a
#: little more, and evaluation picks the best epoch and stops early.
TARGET_EPOCHS = 6
#: MIN_STEPS is also the earliest early stop: a voice is learned slowly.
MIN_STEPS, MAX_STEPS = 40, 2000
MAX_CHECKPOINTS = 8
BASE_LICENCE = "apache-2.0"

FreeGpu = Callable[[], Awaitable[object]]


class TrainingUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class TrainRequest:
    dataset_dir: Path
    voice_id: str
    steps: int | None = None
    #: DNSMOS limit for noisy recordings; None is clean.MIN_OVRL. Lower only for pipeline tests.
    min_dnsmos: float | None = None


def per_step() -> int:
    return BATCH_SIZE * GRAD_ACCUM_STEPS


def default_steps(train_lines: int) -> int:
    return max(MIN_STEPS, min(MAX_STEPS, round(TARGET_EPOCHS * train_lines / per_step())))


def checkpoint_steps(steps: int, train_lines: int) -> list[int]:
    """About one checkpoint per epoch, at most ``MAX_CHECKPOINTS``, always the last step."""
    every = max(5, round(train_lines / per_step()), -(-steps // MAX_CHECKPOINTS))
    return sorted({*range(every, steps, every), steps})


def base_model() -> tuple[str, str]:
    """VoxCPM2's Hub repository and pinned revision, as the engine loads them."""
    from engines.voxcpm2_subprocess import main as sidecar

    return sidecar._DEFAULT_CHECKPOINT, sidecar._DEFAULT_CHECKPOINT_REVISION


def pretrained_path() -> Path:
    """The engine's downloaded weights; training never downloads them itself."""
    from huggingface_hub import snapshot_download

    repo, revision = base_model()
    if os.environ.get("OMNIVOICE_VOXCPM_MODEL", repo) != repo:
        raise TrainingUnavailable("OMNIVOICE_VOXCPM_MODEL points at another model; unset it to train.")
    try:
        return Path(snapshot_download(repo_id=repo, revision=revision, local_files_only=True))
    except Exception as exc:  # noqa: BLE001 — any miss means "not downloaded"
        raise TrainingUnavailable(
            "VoxCPM2's model isn't downloaded yet. Generate one line with VoxCPM2, then train."
        ) from exc


def trainer_python() -> Path:
    from engines.voxcpm2_subprocess import own_venv_python

    python = own_venv_python()
    if python is None:
        raise TrainingUnavailable("VoxCPM2 isn't installed. Install it from Model Catalogue, then train.")
    return python


def quality_scorer(normalize: dataset.Normalize) -> scorers_mod.Scorers:
    if not scorers_mod.status()["ready"]:
        raise TrainingUnavailable(
            "Lingo's quality checks aren't installed. Install them (POST /lingo/eval/install), then train.")
    return scorers_mod.get(normalize)


def _event(kind: str, **fields) -> dict:
    return {"type": kind, **fields}


def eval_lines(table: dict, normalize: dataset.Normalize) -> list[dict]:
    """The held-out evaluation lines as the trainer generates them."""
    document = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    script = script_mod.parse(document)
    return [{"id": line.id, "text": dataset.training_text(ENGINE, script, line, normalize, table),
             "spoken": runner.spoken_text(script, line, normalize), "emotion": line.emotion,
             "seed": line.seed} for line in script.lines]


def base_reference(kept: list[dataset.Recording], script: script_mod.Script,
                   normalize: dataset.Normalize) -> dict | None:
    """The clip the untrained model clones the voice from, as a profile would.

    A calm line of 5-10 s, else the longest line of at most 10 s.
    """
    calm = [r for r in kept if r.line.emotion in ("neutral", "explaining") and 5.0 <= r.seconds <= 10.0]
    pool = calm or [r for r in kept if r.seconds <= 10.0] or kept
    if not pool:
        return None
    chosen = max(pool, key=lambda r: (r.seconds, r.line.id))
    return {"wav": str(chosen.path.resolve()), "text": runner.spoken_text(script, chosen.line, normalize),
            "line_id": chosen.line.id}


def config(run_dir: Path, manifests: dict, pretrained: Path, steps: int, evaluation: dict) -> dict:
    return {
        "pretrained_path": str(pretrained),
        "train_manifest": str(manifests["train"]),
        "val_manifest": str(manifests["val"]),
        "output_dir": str(run_dir / "checkpoints"),
        "stop_file": str(run_dir / "STOP"),
        "lora": dict(LORA),
        "batch_size": BATCH_SIZE,
        "grad_accum_steps": GRAD_ACCUM_STEPS,
        "steps": steps,
        "checkpoint_steps": checkpoint_steps(steps, manifests["train_lines"]),
        "learning_rate": 1e-4,
        "weight_decay": 0.01,
        "warmup_steps": min(100, steps // 10),
        "max_grad_norm": 1.0,
        "max_batch_tokens": 8192,
        "log_interval": 5,
        "seed": 42,
        "eval": evaluation,
    }


def save_voice(run_dir: Path, voice: scorers_mod.Voice) -> None:
    body = {"embedding": voice.embedding.tolist() if voice.embedding is not None else None,
            "prosody_targets": voice.prosody or {}}
    (run_dir / "voice.json").write_text(json.dumps(body, indent=1), encoding="utf-8")


def load_voice(path: Path) -> scorers_mod.Voice:
    import numpy as np

    body = json.loads(path.read_text(encoding="utf-8"))
    embedding = body.get("embedding")
    return scorers_mod.Voice(np.asarray(embedding, dtype=np.float32) if embedding else None,
                             body.get("prosody_targets") or {})


def card(job: dict, choice: dict, result: dict) -> dict:
    repo, revision = base_model()
    return {
        "kind": registry.kind_for(ENGINE),
        "method": job["method"],
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "base_model": {"repo": repo, "revision": revision, "licence": BASE_LICENCE},
        "speaker": job["speaker"],
        "dataset": job["dataset"],
        "directions": job["directions"],
        "emotion_conditioning": "written direction prefix; 'directions' is the table training used",
        "training": {**job["training"], "checkpoint": choice["label"], "history": result.get("history", []),
                     "seconds": result.get("seconds"), "stopped_early": result.get("stopped_early", False)},
        "evaluation": {
            "set": EVAL_SET.name,
            "baseline": {"label": choice["baseline_label"], "summary": choice["baseline"]},
            "chosen": {"label": choice["label"], "summary": choice["summary"]},
            "checkpoints": choice["checkpoints"],
        },
        "gate": {**choice["gate"], "against": job["gate_against"]},
        "listening": {"required": job["listening_required"]},
        **({"parent": job["parent"]} if job.get("parent") else {}),
    }


async def threaded(fn, *args) -> AsyncIterator[dict]:
    """Run blocking ``fn(*args, progress=...)``; yield its progress, then ``{"result"}``."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def progress(done: int, total: int) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, (done, total))

    task = asyncio.ensure_future(asyncio.to_thread(fn, *args, progress=progress))
    while not task.done() or not queue.empty():
        try:
            done, total = await asyncio.wait_for(queue.get(), timeout=0.5)
        except asyncio.TimeoutError:
            continue
        yield {"done": done, "total": total}
    yield {"result": await task}


def new_run_dir() -> tuple[str, Path]:
    run_id = dt.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    run_dir = paths.data_dir() / "train-runs" / run_id
    run_dir.mkdir(parents=True)
    return run_id, run_dir


def run_dir_for(run_id: str) -> Path:
    if not run_id or not all(c.isalnum() or c == "-" for c in run_id):
        raise ValueError(f"Invalid run id {run_id!r}.")
    folder = paths.data_dir() / "train-runs" / run_id
    if not (folder / "job.json").is_file():
        raise ValueError(f"No training run {run_id!r} to resume.")
    return folder


async def run(request: TrainRequest, normalize: dataset.Normalize, free_gpu: FreeGpu, *,
              python: Path | None = None, pretrained: Path | None = None,
              scorer: scorers_mod.Scorers | None = None) -> AsyncIterator[dict]:
    """Check, clean, train, evaluate and register. Yields job events."""
    report = dataset.check(request.dataset_dir)
    if not report.ok:
        yield _event("error", error_code="lingo_dataset_invalid", reason="; ".join(report.errors))
        return
    holder = f"training voice {request.voice_id}"
    try:
        python = python or trainer_python()
        pretrained = pretrained or pretrained_path()
        scorer = scorer or quality_scorer(normalize)
        gpu.claim(holder)
    except (TrainingUnavailable, gpu.Busy) as exc:
        yield _event("error", error_code="lingo_training_unavailable", reason=str(exc))
        return
    try:
        run_id, run_dir = new_run_dir()
        yield _event("progress", stage="freeing_gpu", pct=0, run_id=run_id)
        await free_gpu()

        yield _event("progress", stage="checking_recordings", pct=0, run_id=run_id)
        cleaned = None
        min_ovrl = clean.MIN_OVRL if request.min_dnsmos is None else request.min_dnsmos
        check = functools.partial(clean.run, min_ovrl=min_ovrl)
        async for item in threaded(check, report, run_dir / "clean", normalize, scorer):
            if "result" in item:
                cleaned = item["result"]
            else:
                yield _event("progress", stage="checking_recordings",
                             pct=round(100 * item["done"] / max(1, item["total"])))
        clean.save(cleaned, run_dir / "clean" / "report.json")
        yield _event("data_report", **cleaned.as_dict())
        if not cleaned.ok:
            yield _event("error", error_code="lingo_dataset_invalid", reason="; ".join(cleaned.errors),
                         run_id=run_id, excluded=cleaned.excluded)
            return

        table = dataset.directions(ENGINE)
        manifests = dataset.write_manifests(report, ENGINE, run_dir, normalize, recordings=cleaned.kept,
                                            table=table)
        voice = scorers_mod.Voice(cleaned.voice_embedding, cleaned.prosody_targets)
        save_voice(run_dir, voice)
        steps = request.steps or default_steps(manifests["train_lines"])
        evaluation = {"dir": str(run_dir / "eval"), "lines": eval_lines(table, normalize),
                      "base_reference": base_reference(cleaned.kept, report.script, normalize)}
        cfg = config(run_dir, manifests, pretrained, steps, evaluation)
        (run_dir / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        speaker = report.speaker or {}
        consent = speaker.get("consent", {})
        job = {
            "method": "lora", "engine": ENGINE, "voice_id": request.voice_id, "script": TRAINER.name,
            "baseline": "base", "listening_required": False,
            "gate_against": "the untrained model cloning this voice from one of its recordings",
            "speaker": {"id": speaker.get("id"), "display_name": speaker.get("display_name"),
                        "consent_signed": consent.get("signed"), "consent_covers": consent.get("covers", [])},
            "dataset": {"folder": str(Path(request.dataset_dir).resolve()), "sha256": manifests["sha256"],
                        "train_lines": manifests["train_lines"], "val_lines": manifests["val_lines"],
                        "ref_lines": manifests["ref_lines"], "minutes": round(cleaned.minutes, 2),
                        "min_dnsmos": cleaned.min_ovrl,
                        "excluded": cleaned.excluded,
                        "minutes_per_emotion": dataset.Report(usable=cleaned.kept).minutes_per_emotion()},
            "directions": table,
            "training": {"lora": cfg["lora"], "steps": steps, "min_steps": min(MIN_STEPS, steps),
                         "batch_size": BATCH_SIZE,
                         "grad_accum_steps": GRAD_ACCUM_STEPS, "learning_rate": cfg["learning_rate"],
                         "reference_share": dataset.REF_SHARE},
        }
        (run_dir / "job.json").write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
        async for event in train_and_register(run_id, run_dir, job, python, voice, scorer):
            yield event
    finally:
        gpu.release(holder)
        await asyncio.to_thread(scorer.release)


async def resume(run_id: str, normalize: dataset.Normalize, free_gpu: FreeGpu, *,
                 python: Path | None = None, scorer: scorers_mod.Scorers | None = None) -> AsyncIterator[dict]:
    """Continue a run that crashed or was stopped, from its last checkpoint."""
    try:
        run_dir = run_dir_for(run_id)
        job = json.loads((run_dir / "job.json").read_text(encoding="utf-8"))
        python = python or trainer_python()
        scorer = scorer or quality_scorer(normalize)
        holder = f"training voice {job['voice_id']}"
        gpu.claim(holder)
    except (ValueError, TrainingUnavailable, gpu.Busy) as exc:
        yield _event("error", error_code="lingo_training_unavailable", reason=str(exc))
        return
    try:
        (run_dir / "STOP").unlink(missing_ok=True)  # left by the cancel being resumed from
        yield _event("progress", stage="freeing_gpu", pct=0, run_id=run_id)
        await free_gpu()
        cfg_path = run_dir / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["resume"] = True
        evals_path = run_dir / "evals.json"
        done_labels = set(json.loads(evals_path.read_text(encoding="utf-8"))) if evals_path.is_file() else set()
        if cfg.get("eval") is not None:
            cfg["eval"]["skip_base"] = job["baseline"] in done_labels
        cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        voice = load_voice(run_dir / "voice.json")
        async for event in train_and_register(run_id, run_dir, job, python, voice, scorer):
            yield event
    finally:
        gpu.release(holder)
        await asyncio.to_thread(scorer.release)


async def train_and_register(run_id: str, run_dir: Path, job: dict, python: Path, voice: scorers_mod.Voice,
                             scorer: scorers_mod.Scorers) -> AsyncIterator[dict]:
    """Launch the trainer, answer its scoring, then register the chosen checkpoint."""
    # Runs started before min_steps existed keep their old early stop.
    min_steps = (job.get("training") or {}).get("min_steps", 0)
    evaluations = jobrun.Evaluations(run_dir / "evals.json", job["baseline"], min_steps)
    bridge = jobrun.Bridge(scorer, voice, evaluations)
    outcome: dict = {}
    with open(run_dir / "train.log", "a", encoding="utf-8") as log:
        proc = jobrun.spawn(python, SIDECAR_DIR / job["script"], run_dir / "config.json", run_dir, log)
        async for event in jobrun.drive(proc, run_dir, bridge, outcome):
            yield {**event, "run_id": run_id} if event.get("type") == "progress" else event
    code, result = outcome.get("code"), outcome.get("done")
    choice = evaluations.choose()
    if code != 0 or not result or choice is None:
        if outcome.get("failure"):
            reason = outcome["failure"]
        elif code == 0 and result:
            reason = "No checkpoint was evaluated."
        else:
            reason = f"The trainer exited with code {code}; see {run_dir / 'train.log'}."
        yield _event("error", error_code="lingo_training_failed", reason=reason, run_id=run_id,
                     resumable=(run_dir / "checkpoints" / "state.pt").is_file())
        return
    yield _event("progress", stage="registering", pct=100, run_id=run_id)
    version = register(run_dir, job, choice, result)
    adapter = registry.adapter_id(ENGINE, job["voice_id"], version)
    for name in ("checkpoints", "datasets-cache", "eval", "rollouts"):
        shutil.rmtree(run_dir / name, ignore_errors=True)
    for wav in (run_dir / "clean").glob("*.wav"):
        wav.unlink(missing_ok=True)
    problems = registry.activation_problems(registry.card(ENGINE, job["voice_id"], version))
    yield _event("done", adapter_id=adapter, version=version, run_id=run_id, checkpoint=choice["label"],
                 gate=choice["gate"], summary=choice["summary"], baseline=choice["baseline"],
                 can_activate=not problems, activation_problems=problems)


def register(run_dir: Path, job: dict, choice: dict, result: dict) -> str:
    source = Path(json.loads((run_dir / "config.json").read_text(encoding="utf-8"))["output_dir"])
    extra = {
        "voice.json": run_dir / "voice.json",
        "listening/before": run_dir / "eval" / choice["baseline_label"],
        "listening/after": run_dir / "eval" / choice["label"],
    }
    return registry.register(ENGINE, job["voice_id"], source / choice["label"], card(job, choice, result),
                             extra=extra)
