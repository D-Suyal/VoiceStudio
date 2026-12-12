"""GRPO for a trained VoxCPM2 voice. Runs in the VoxCPM2 engine's own venv.

Starts from a fine-tuned LoRA adapter and improves it with group relative
policy optimisation (GRPO), adapted to VoxCPM2 the way Flow-GRPO
(arXiv 2505.05470) adapts it to flow-matching models:

* VoxCPM2 draws each audio patch with a 10-step flow sampler. In each take,
  ``window`` of those steps are made stochastic (an SDE step with a known
  Gaussian), so the take has a likelihood under the current weights.
* For every training line, ``group_size`` takes are drawn and the app scores
  them (words, sanity, the teacher's prosody per emotion, voice, sound). The
  app turns the scores into group-normalised advantages
  (``lingo.eval.gate.advantages``).
* The loss raises the likelihood of better-than-average takes, with a KL
  penalty (``beta``) towards the adapter it started from. One update per batch
  of takes, so the policy ratio is exactly 1 and no clipping is needed.

Only the LoRA weights change. The stop decision is deterministic in VoxCPM2
and is not trained here; it improves through the conditioning it reads.

Usage::

    python grpo.py <config.json>
"""

from __future__ import annotations

import json
import random
import shutil
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    Channel, eligible_steps, emit, load_lora, load_model, lora_tensors, patch_conditions,
    rollout, save_lora, set_lora_tensors, step_log_prob, time_span,
)
from train import evaluate  # noqa: E402

STATE_FILE = "state.pt"


def _stack(records: list[list[tuple]]) -> dict:
    """Per-patch records to ``{step: (x, x_next)}`` stacked over patches."""
    import torch

    by_step: dict[int, tuple[list, list]] = {}
    for patch in records:
        for step, x, x_next in patch:
            xs, nexts = by_step.setdefault(step, ([], []))
            xs.append(x)
            nexts.append(x_next)
    return {step: (torch.cat(xs, 0), torch.cat(nexts, 0)) for step, (xs, nexts) in by_step.items()}


def train(cfg: dict, channel: Channel | None = None) -> int:
    import torch
    from torch.optim import AdamW

    channel = channel or Channel()
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stop_file = Path(cfg["stop_file"])
    base = cfg["pretrained_path"]
    steps = int(cfg["steps"])
    group = int(cfg["group_size"])
    per_step = int(cfg["prompts_per_step"])
    beta = float(cfg["beta"])
    noise = float(cfg["noise_level"])
    sampling_steps = int(cfg.get("sampling_steps", 10))
    cfg_value = float(cfg.get("cfg_value", 2.0))
    eval_every = max(1, int(cfg["eval_every"]))
    eval_cfg = cfg.get("eval")
    prompts = cfg["prompts"]
    rng = random.Random(int(cfg.get("seed", 42)))

    emit({"type": "stage", "stage": "loading_model"})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(base, cfg["lora"], cfg.get("frozen_dtype", "bfloat16")).to(device)
    load_lora(model, Path(cfg["adapter_dir"]))
    reference = lora_tensors(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable, lr=float(cfg["learning_rate"]), weight_decay=float(cfg["weight_decay"]))
    span = time_span(sampling_steps)
    eligible = eligible_steps(span)
    window = min(int(cfg["window"]), len(eligible))

    start_step, saved, history = 0, [], []
    state_path = out_dir / STATE_FILE
    if cfg.get("resume") and state_path.is_file():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        load_lora(model, out_dir / "last")
        optimizer.load_state_dict(state["optimizer"])
        rng.setstate(state["rng"])
        start_step, saved, history = int(state["step"]), list(state["saved"]), list(state["history"])
        emit({"type": "notice", "message": f"Resumed at step {start_step} of {steps}."})

    emit({"type": "stage", "stage": "training", "trainable_parameters": sum(p.numel() for p in trainable),
          "prompts": len(prompts), "start_step": start_step})
    if eval_cfg and start_step == 0 and not eval_cfg.get("skip_base"):
        evaluate(model, channel, eval_cfg, "start")

    started = time.monotonic()
    stopped_early = False
    for step in range(start_step, steps):
        if stop_file.exists():
            emit({"type": "stopped", "step": step})
            return 3
        done = step + 1
        batch = rng.sample(prompts, min(per_step, len(prompts)))
        folder = out_dir / "rollouts" / f"step-{done:06d}"
        takes, items = [], []
        for prompt in batch:
            for g in range(group):
                key = f"{prompt['id']}-{g}"
                take = rollout(model, prompt["text"], folder / f"{key}.wav", rng.randrange(2**31),
                               set(rng.sample(eligible, window)), noise, sampling_steps, cfg_value)
                takes.append(take)
                items.append({"key": key, "wav": str(folder / f"{key}.wav"), "spoken": prompt["spoken"],
                              "emotion": prompt["emotion"], "group": prompt["id"]})
        reply = channel.request("score", purpose="rollout", label=f"step-{done:06d}", items=items)
        shutil.rmtree(folder, ignore_errors=True)
        advantages = reply["advantages"]

        optimizer.zero_grad(set_to_none=True)
        model.train()
        current = lora_tensors(model)
        kl_total = 0.0
        for take, advantage in zip(takes, advantages):
            records = _stack(take["records"])
            if not records:
                continue
            with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                set_lora_tensors(model, reference)
                mu_ref, cond_ref = patch_conditions(model, take["text_ids"], take["feats"])
                _, _, ref_means = step_log_prob(model.feat_decoder, mu_ref, cond_ref, records, span,
                                                noise, cfg_value)
                set_lora_tensors(model, current)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                mu, cond = patch_conditions(model, take["text_ids"], take["feats"])
                log_prob, kl, _ = step_log_prob(model.feat_decoder, mu, cond, records, span, noise,
                                                cfg_value, reference=ref_means)
            loss = (-float(advantage) * torch.exp(log_prob - log_prob.detach()) + beta * kl) / len(takes)
            loss.backward()
            kl_total += float(kl.detach())
        torch.nn.utils.clip_grad_norm_(trainable, max_norm=float(cfg["max_grad_norm"]))
        optimizer.step()

        elapsed = time.monotonic() - started
        event = {"type": "progress", "step": done, "steps": steps, "kl": round(kl_total / max(1, len(takes)), 6),
                 "reward": reply.get("reward"), "eta_s": round(elapsed / max(1, done - start_step) * (steps - done))}
        if torch.cuda.is_available():
            event["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        emit(event)
        history.append({"step": done, "reward": reply.get("reward"), "kl": event["kl"]})

        if done % eval_every == 0 or done == steps:
            label = f"step-{done:06d}"
            save_lora(model, out_dir / label, base)
            saved.append(label)
            save_lora(model, out_dir / "last", base)
            state = {"step": done, "optimizer": optimizer.state_dict(), "rng": rng.getstate(),
                     "saved": saved, "history": history}
            tmp = out_dir / (STATE_FILE + ".part")
            torch.save(state, tmp)
            tmp.replace(state_path)
            emit({"type": "validation", "step": done, "label": label})
            if eval_cfg and not evaluate(model, channel, eval_cfg, label):
                stopped_early = done < steps
                break

    emit({"type": "done", "checkpoints": saved, "history": history, "stopped_early": stopped_early,
          "seconds": round(time.monotonic() - started)})
    return 0


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: grpo.py <config.json>", file=sys.stderr)
        return 2
    try:
        cfg = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
        return train(cfg)
    except Exception as exc:  # noqa: BLE001 — reported to the job, details to the log
        traceback.print_exc()
        message = f"{type(exc).__name__}: {exc}"
        if "out of memory" in str(exc).lower():
            message += " Close other GPU apps, or lower group_size."
        emit({"type": "error", "message": message})
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
