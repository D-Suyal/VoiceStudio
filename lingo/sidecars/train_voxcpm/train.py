"""Lingo's VoxCPM2 LoRA trainer. Runs in the VoxCPM2 engine's own venv.

Adapted from VoxCPM 2.0.3 ``scripts/train_voxcpm_finetune.py``
(Copyright OpenBMB, Apache License 2.0). Changes from upstream:

* one process (no torchrun); JSON progress lines on stdout; a stop file;
* a checkpoint at every step listed in ``checkpoint_steps`` (about one per
  epoch), each kept, plus a resumable training state after a crash;
* each checkpoint, and the untrained model cloning the voice from a reference
  clip, generates the evaluation lines and asks the app to score them. The app
  keeps the best checkpoint by those scores, not by validation loss (the
  VoxCPM guide: validation loss does not always track quality), and can stop
  training early when the scores stop improving.

Usage::

    python train.py <config.json>

The config is written by ``lingo.train.voxcpm_lora``.
"""

from __future__ import annotations

import json
import math
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import Channel, emit, generate, load_lora, load_model, save_lora  # noqa: E402

LAMBDAS = {"loss/diff": 1.0, "loss/stop": 1.0}
MAX_VAL_BATCHES = 10
STATE_FILE = "state.pt"


def evaluate(model, channel: Channel, eval_cfg: dict, label: str, reference: dict | None = None) -> bool:
    """Generate the evaluation lines, have them scored; whether to go on training."""
    folder = Path(eval_cfg["dir"]) / label
    items = []
    for index, line in enumerate(eval_cfg["lines"]):
        emit({"type": "stage", "stage": "evaluating", "label": label, "line": index + 1,
              "lines": len(eval_cfg["lines"])})
        wav = folder / f"{line['id']}.wav"
        generate(model, line["text"], wav, int(line["seed"]), reference=reference,
                 steps=int(eval_cfg.get("steps", 10)), cfg_value=float(eval_cfg.get("cfg_value", 2.0)))
        items.append({"key": line["id"], "wav": str(wav), "spoken": line["spoken"], "emotion": line["emotion"]})
    reply = channel.request("score", purpose="eval", label=label, items=items)
    return bool(reply.get("continue", True))


def _save_state(out_dir: Path, unwrapped, base: str, optimizer, scheduler, step: int, extra: dict) -> None:
    import torch

    save_lora(unwrapped, out_dir / "last", base)
    state = {"step": step, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
             "torch_rng": torch.get_rng_state(), **extra}
    if torch.cuda.is_available():
        state["cuda_rng"] = torch.cuda.get_rng_state()
    tmp = out_dir / (STATE_FILE + ".part")
    torch.save(state, tmp)
    tmp.replace(out_dir / STATE_FILE)


def train(cfg: dict, channel: Channel | None = None) -> int:
    import torch
    from torch.optim import AdamW
    from transformers import get_cosine_schedule_with_warmup
    from voxcpm.training import Accelerator, BatchProcessor, build_dataloader, load_audio_text_datasets
    from voxcpm.training.data import compute_sample_lengths

    channel = channel or Channel()
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stop_file = Path(cfg["stop_file"])
    batch_size = int(cfg["batch_size"])
    grad_accum = max(1, int(cfg["grad_accum_steps"]))
    steps = int(cfg["steps"])
    checkpoints_at = sorted({int(s) for s in cfg.get("checkpoint_steps", [steps]) if 0 < int(s) <= steps} | {steps})
    eval_cfg = cfg.get("eval")
    base = cfg["pretrained_path"]

    accelerator = Accelerator(amp=True, seed=int(cfg.get("seed", 42)))
    emit({"type": "stage", "stage": "loading_model"})
    model = load_model(base, cfg["lora"], cfg.get("frozen_dtype", "bfloat16"))
    tokenizer = model.text_tokenizer
    sample_rate = model.audio_vae.sample_rate

    emit({"type": "stage", "stage": "preparing_data"})
    train_ds, val_ds = load_audio_text_datasets(
        train_manifest=cfg["train_manifest"], val_manifest=cfg["val_manifest"], sample_rate=sample_rate
    )

    def tokenize(batch):
        return {"text_ids": [tokenizer(text) for text in batch["text"]]}

    train_ds = train_ds.map(tokenize, batched=True, remove_columns=["text"])
    val_ds = val_ds.map(tokenize, batched=True, remove_columns=["text"])

    # Drop lines too long for one batch on this GPU, as upstream does.
    fps = model.audio_vae.sample_rate / model.audio_vae.hop_length
    limit = int(cfg["max_batch_tokens"]) // batch_size
    lengths = compute_sample_lengths(train_ds, audio_vae_fps=fps, patch_size=model.config.patch_size)
    keep = [i for i, n in enumerate(lengths) if n <= limit]
    if len(keep) < len(train_ds):
        emit({"type": "notice", "message": f"{len(train_ds) - len(keep)} lines too long to train on were skipped."})
    train_ds = train_ds.select(keep)
    if len(train_ds) < batch_size:
        raise ValueError("Too few training lines left after skipping the long ones.")
    samples = len(train_ds)

    train_loader = build_dataloader(train_ds, accelerator=accelerator, batch_size=batch_size,
                                    num_workers=0, drop_last=True)
    val_loader = build_dataloader(val_ds, accelerator=accelerator, batch_size=batch_size,
                                  num_workers=0, drop_last=False)
    # The VAE stays on the model: evaluation decodes takes with it.
    processor = BatchProcessor(config=model.config, audio_vae=model.audio_vae, dataset_cnt=1,
                               device=accelerator.device)
    model = accelerator.prepare_model(model)
    unwrapped = accelerator.unwrap(model)
    unwrapped.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable, lr=float(cfg["learning_rate"]), weight_decay=float(cfg["weight_decay"]))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(cfg["warmup_steps"]), num_training_steps=steps
    )

    start_step = 0
    history: list[dict] = []
    saved: list[str] = []
    state_path = out_dir / STATE_FILE
    if cfg.get("resume") and state_path.is_file():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        load_lora(unwrapped, out_dir / "last")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng"])
        if "cuda_rng" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state(state["cuda_rng"])
        start_step, history, saved = int(state["step"]), list(state["history"]), list(state["saved"])
        emit({"type": "notice", "message": f"Resumed at step {start_step} of {steps}."})

    emit({"type": "stage", "stage": "training", "trainable_parameters": sum(p.numel() for p in trainable),
          "train_lines": samples, "val_lines": len(val_ds), "start_step": start_step})

    if eval_cfg and not eval_cfg.get("skip_base") and start_step == 0:
        unwrapped.set_lora_enabled(False)
        try:
            evaluate(unwrapped, channel, eval_cfg, "base", reference=eval_cfg.get("base_reference"))
        finally:
            unwrapped.set_lora_enabled(True)

    def losses(batch, progress: float) -> dict:
        p = processor(batch)
        with accelerator.autocast(dtype=torch.bfloat16):
            outputs = model(p["text_tokens"], p["text_mask"], p["audio_feats"], p["audio_mask"],
                            p["loss_mask"], p["position_ids"], p["labels"], progress=progress)
        return {k: v for k, v in outputs.items() if k.startswith("loss/")}

    def validate() -> float:
        model.eval()
        totals = []
        with torch.no_grad():
            for index, batch in enumerate(val_loader):
                if index >= MAX_VAL_BATCHES:
                    break
                parts = losses(batch, 0.0)
                totals.append(float(sum(LAMBDAS.get(k, 1.0) * v for k, v in parts.items())))
        model.train()
        return sum(totals) / len(totals) if totals else math.inf

    batches = iter(train_loader)

    def next_batch():
        nonlocal batches
        try:
            return next(batches)
        except StopIteration:
            batches = iter(train_loader)
            return next(batches)

    started = time.monotonic()
    log_every = max(1, int(cfg["log_interval"]))
    stopped_early = False
    for step in range(start_step, steps):
        if stop_file.exists():
            emit({"type": "stopped", "step": step})
            return 3
        optimizer.zero_grad(set_to_none=True)
        last = {}
        for micro in range(grad_accum):
            context = accelerator.no_sync() if micro < grad_accum - 1 else _nullcontext()
            with context:
                parts = losses(next_batch(), step / max(1, steps))
                total = sum(LAMBDAS.get(k, 1.0) * v for k, v in parts.items()) / grad_accum
                accelerator.backward(total)
            last = {k: float(v.detach()) for k, v in parts.items()}
        scaler = getattr(accelerator, "scaler", None)
        if scaler is not None:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(unwrapped.parameters(), max_norm=float(cfg["max_grad_norm"]))
        accelerator.step(optimizer)
        accelerator.update()
        scheduler.step()

        done = step + 1
        if done % log_every == 0 or done == steps:
            elapsed = time.monotonic() - started
            event = {"type": "progress", "step": done, "steps": steps,
                     "loss": round(sum(last.values()), 5), "lr": optimizer.param_groups[0]["lr"],
                     "epoch": round(done * grad_accum * batch_size / samples, 2),
                     "eta_s": round(elapsed / max(1, done - start_step) * (steps - done))}
            if torch.cuda.is_available():
                event["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            emit(event)
        if done in checkpoints_at:
            label = f"step-{done:06d}"
            val_loss = validate()
            save_lora(unwrapped, out_dir / label, base)
            saved.append(label)
            history.append({"step": done, "label": label, "val_loss": round(val_loss, 5)})
            emit({"type": "validation", "step": done, "label": label, "val_loss": round(val_loss, 5)})
            _save_state(out_dir, unwrapped, base, optimizer, scheduler, done,
                        {"history": history, "saved": saved})
            if eval_cfg and not evaluate(unwrapped, channel, eval_cfg, label):
                stopped_early = done < steps
                break

    emit({"type": "done", "checkpoints": saved, "history": history, "stopped_early": stopped_early,
          "seconds": round(time.monotonic() - started)})
    return 0


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: train.py <config.json>", file=sys.stderr)
        return 2
    try:
        cfg = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
        return train(cfg)
    except Exception as exc:  # noqa: BLE001 — reported to the job, details to the log
        traceback.print_exc()
        message = f"{type(exc).__name__}: {exc}"
        if "out of memory" in str(exc).lower():
            message += " Close other GPU apps, or train with a smaller batch."
        emit({"type": "error", "message": message})
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
