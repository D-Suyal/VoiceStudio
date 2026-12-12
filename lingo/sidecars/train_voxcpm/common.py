"""Shared parts of Lingo's VoxCPM2 trainers. Runs in the VoxCPM2 engine's venv.

Parts adapted from VoxCPM 2.0.3 (Copyright OpenBMB, Apache License 2.0):
``patch_conditions`` follows ``VoxCPM2Model.forward`` and ``guided_velocity``
follows ``UnifiedCFM.solve_euler``. Imports nothing from the app.

Talking to the app: events are JSON lines on stdout. When a trainer needs
takes scored (Whisper, WeSpeaker and DNSMOS live in the app's process), it
writes a ``score`` request and reads the app's one-line JSON reply on stdin.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

AUDIO_START = 101


def emit(event: dict) -> None:
    sys.stdout.write(json.dumps(event, ensure_ascii=False) + "\n")
    sys.stdout.flush()


class Channel:
    """Request/reply with the app over stdout/stdin."""

    def __init__(self, stdin=None):
        self._stdin = stdin or sys.stdin
        self._next = 0

    def request(self, kind: str, **payload) -> dict:
        self._next += 1
        emit({"type": kind, "id": self._next, **payload})
        line = self._stdin.readline()
        if not line:
            raise RuntimeError("The app closed the scoring channel.")
        reply = json.loads(line)
        if reply.get("id") != self._next:
            raise RuntimeError(f"Scoring reply {reply.get('id')} does not answer request {self._next}.")
        if reply.get("error"):
            raise RuntimeError(f"Scoring failed: {reply['error']}")
        return reply


def load_model(pretrained: str, lora: dict, frozen_dtype: str = "bfloat16"):
    """VoxCPM2 in training mode with LoRA layers; the frozen base in bf16.

    Upstream keeps the frozen base in fp32: ~8 GB for VoxCPM2, past a 16 GB
    card with batch 2 (measured 17.5 GB). Generation runs the base in bf16
    anyway; the trained LoRA weights and the audio VAE stay fp32.
    """
    import torch
    from voxcpm.model import VoxCPM2Model
    from voxcpm.model.voxcpm2 import LoRAConfig

    model = VoxCPM2Model.from_local(pretrained, optimize=False, training=True, lora_config=LoRAConfig(**lora))
    if frozen_dtype == "bfloat16":
        for name, param in model.named_parameters():
            if not param.requires_grad and not name.startswith("audio_vae."):
                param.data = param.data.to(torch.bfloat16)
    return model


def save_lora(model, folder: Path, base_model: str) -> None:
    from safetensors.torch import save_file

    folder.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items() if "lora_" in k}
    tmp = folder / "lora_weights.safetensors.part"
    save_file(state, str(tmp))
    os.replace(tmp, folder / "lora_weights.safetensors")
    info = {"base_model": base_model, "lora_config": model.lora_config.model_dump()}
    (folder / "lora_config.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def load_lora(model, folder: Path) -> None:
    loaded, skipped = model.load_lora_weights(str(folder))
    if skipped or not loaded:
        raise ValueError(f"The adapter in {folder} does not fit this model ({len(skipped)} keys skipped).")


def lora_tensors(model) -> dict:
    return {name: p.detach().clone() for name, p in model.named_parameters() if "lora_" in name}


def set_lora_tensors(model, tensors: dict) -> None:
    import torch

    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in tensors:
                p.copy_(tensors[name])


def spoken_controls(text: str) -> tuple[str, bool]:
    """``text`` as the app's sidecar sends it, and whether it carries a direction."""
    text = re.sub(r"\s+", " ", text.replace("\n", " ")).strip()
    return text, bool(re.match(r"^\s*\([^()]*\)", text))


def generate(model, text: str, out_path: Path, seed: int, *, reference: dict | None = None,
             steps: int = 10, cfg_value: float = 2.0) -> float:
    """One take of ``text`` written to ``out_path``; returns its length in seconds.

    ``reference`` (``{"wav", "text"}``) clones a voice as the app does for a
    profile: a direction makes it timbre-only, no direction continues it.
    """
    import soundfile as sf
    import torch

    text, directed = spoken_controls(text)
    kwargs = {"prompt_text": "", "prompt_wav_path": "", "reference_wav_path": ""}
    if reference:
        kwargs["reference_wav_path"] = reference["wav"]
        if not directed and reference.get("text"):
            kwargs["prompt_wav_path"] = reference["wav"]
            kwargs["prompt_text"] = reference["text"]
    was_training = model.training
    model.eval()
    torch.manual_seed(seed)
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            wav = model.generate(target_text=text, max_len=min(4096, max(256, len(text) * 6)),
                                 inference_timesteps=steps, cfg_value=cfg_value, retry_badcase=False,
                                 retry_badcase_max_times=1, **kwargs)
    finally:
        model.train(was_training)
    audio = wav.float().reshape(-1).cpu().numpy()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), audio, model.sample_rate, subtype="PCM_16")
    return len(audio) / model.sample_rate


# ---------------------------------------------------------------------------
# GRPO: a stochastic sampler whose steps have a likelihood (Flow-GRPO, arXiv
# 2505.05470), and the teacher-forced conditioning to score them again.
# ---------------------------------------------------------------------------


def guided_velocity(decoder, x, mu, t, cond, cfg_value: float, zero_star: bool = True):
    """The classifier-free-guided velocity ``UnifiedCFM.solve_euler`` steps with."""
    import torch

    b = x.size(0)
    t_in = torch.full((2 * b,), float(t), device=x.device, dtype=x.dtype)
    dt_in = torch.zeros_like(t_in)  # VoxCPM2 is not in mean mode
    x_in = torch.cat([x, x], dim=0)
    mu_in = torch.cat([mu, torch.zeros_like(mu)], dim=0)
    cond_in = torch.cat([cond, cond], dim=0)
    out = decoder.estimator(x_in, mu_in, t_in, cond_in, dt_in)
    cond_v, uncond_v = torch.split(out, [b, b], dim=0)
    if zero_star:
        positive, negative = cond_v.reshape(b, -1), uncond_v.reshape(b, -1)
        scale = (positive * negative).sum(1, keepdim=True) / ((negative**2).sum(1, keepdim=True) + 1e-8)
        scale = scale.view(b, *([1] * (cond_v.dim() - 1)))
    else:
        scale = 1.0
    return uncond_v * scale + cfg_value * (cond_v - uncond_v * scale)


def sde_sigma(t: float, noise_level: float) -> float:
    return noise_level * math.sqrt(t / (1 - t))


def sde_mean(x, v, t: float, dt: float, sigma: float):
    """Mean of the SDE step from noise level ``t`` to ``t - dt`` (Flow-GRPO, eq. 9)."""
    return x - dt * (v + (sigma**2) / (2 * t) * (x + (1 - t) * v))


def time_span(steps: int, sway: float = 1.0):
    import torch

    span = torch.linspace(1, 0, steps + 1)
    return (span + sway * (torch.cos(torch.pi / 2 * span) - 1 + span)).tolist()


def eligible_steps(span: list[float], max_t: float = 0.95) -> list[int]:
    """Steps that may be stochastic: not the zero-velocity first step, and t below ``max_t``."""
    zero_init = max(1, int(len(span) * 0.04))
    return [s for s in range(zero_init + 1, len(span)) if 0 < span[s - 1] <= max_t]


class Recorder:
    """Replaces the CFM decoder's sampler for one take.

    Every step is the usual Euler step except those in ``window``, which are
    SDE steps with recorded inputs and outputs. ``patches`` collects each
    generated patch, in order.
    """

    def __init__(self, decoder, window: set[int], noise_level: float):
        self.decoder = decoder
        self.window = window
        self.noise_level = noise_level
        self.patches: list = []
        self.records: list[list[tuple]] = []  # per patch: (step, x, x_next)

    def __call__(self, mu, n_timesteps, patch_size, cond, temperature=1.0, cfg_value=1.0,
                 sway_sampling_coef=1.0, use_cfg_zero_star=True):
        import torch

        x = torch.randn((mu.size(0), self.decoder.in_channels, patch_size), device=mu.device, dtype=mu.dtype)
        x = x * temperature
        span = time_span(n_timesteps, sway_sampling_coef)
        zero_init = max(1, int(len(span) * 0.04))
        records = []
        for step in range(1, len(span)):
            t, t_next = span[step - 1], span[step]
            dt = t - t_next
            if use_cfg_zero_star and step <= zero_init:
                continue  # zero velocity: x is unchanged
            v = guided_velocity(self.decoder, x, mu, t, cond, cfg_value, use_cfg_zero_star)
            if step in self.window:
                sigma = sde_sigma(t, self.noise_level)
                mean = sde_mean(x.float(), v.float(), t, dt, sigma)
                x_next = mean + sigma * math.sqrt(dt) * torch.randn_like(mean)
                records.append((step, x.float().cpu(), x_next.cpu()))
                x = x_next.to(x.dtype)
            else:
                x = x - dt * v
        self.records.append(records)
        self.patches.append(x.detach().float().cpu())
        return x


def rollout(model, text: str, out_path: Path, seed: int, window: set[int], noise_level: float,
            steps: int = 10, cfg_value: float = 2.0) -> dict:
    """A stochastic take, its audio, and what training needs to score it again."""
    import torch

    decoder = model.feat_decoder
    recorder = Recorder(decoder, window, noise_level)
    decoder.forward = recorder  # instance attribute: nn.Module.__call__ finds it first
    try:
        seconds = generate(model, text, out_path, seed, steps=steps, cfg_value=cfg_value)
    finally:
        del decoder.forward
    text, _ = spoken_controls(text)
    return {
        "text_ids": list(model.text_tokenizer(text)) + [AUDIO_START],
        "feats": torch.cat([p.transpose(1, 2) for p in recorder.patches], dim=0),  # [T, P, D]
        "records": recorder.records,
        "seconds": seconds,
    }


def patch_conditions(model, text_ids: list[int], feats):
    """Teacher-forced DiT conditioning and previous patch for every generated patch.

    Mirrors ``VoxCPM2Model.forward`` up to the diffusion loss, for one sequence
    of ``text_ids`` (ending in the audio-start token) followed by ``feats``.
    """
    import torch
    from einops import rearrange

    device = next(p for p in model.parameters() if p.is_floating_point()).device
    dtype = torch.bfloat16
    n_text, n_audio = len(text_ids), feats.size(0)
    tokens = torch.tensor(text_ids + [0] * n_audio, dtype=torch.long, device=device)[None]
    text_mask = torch.tensor([1] * n_text + [0] * n_audio, dtype=dtype, device=device)[None]
    audio_mask = torch.tensor([0] * n_text + [1] * n_audio, dtype=dtype, device=device)[None]
    pad = torch.zeros((n_text,) + tuple(feats.shape[1:]), dtype=dtype, device=device)
    audio_feats = torch.cat([pad, feats.to(device, dtype)], dim=0)[None]

    feat_embed = model.enc_to_lm_proj(model.feat_encoder(audio_feats))
    scale_emb = model.config.lm_config.scale_emb if model.config.lm_config.use_mup else 1.0
    text_embed = model.base_lm.embed_tokens(tokens) * scale_emb
    combined = text_mask.unsqueeze(-1) * text_embed + audio_mask.unsqueeze(-1) * feat_embed
    enc, _ = model.base_lm(inputs_embeds=combined, is_causal=True)
    enc = enc.to(dtype)
    enc = model.fsq_layer(enc) * audio_mask.unsqueeze(-1) + enc * text_mask.unsqueeze(-1)
    lm_hidden = torch.cat((torch.zeros_like(enc[:, :1]), enc[:, :-1]), dim=1)
    residual_in = model.fusion_concat_proj(torch.cat((enc, audio_mask.unsqueeze(-1) * feat_embed), dim=-1))
    residual, _ = model.residual_lm(inputs_embeds=residual_in, is_causal=True)
    residual = residual.to(dtype)
    residual_hidden = torch.cat((torch.zeros_like(residual[:, :1]), residual[:, :-1]), dim=1)
    dit_hidden = torch.cat((model.lm_to_dit_proj(lm_hidden), model.res_to_dit_proj(residual_hidden)), dim=-1)
    previous = torch.cat((torch.zeros_like(audio_feats[:, :1]), audio_feats[:, :-1]), dim=1)
    mu = dit_hidden[0, n_text:]  # [T, H]
    cond = rearrange(previous[0, n_text:], "t p d -> t d p").contiguous()  # [T, D, P]
    return mu, cond


def step_log_prob(decoder, mu, cond, records_by_step: dict, span: list[float], noise_level: float,
                  cfg_value: float, reference=None):
    """Mean log-likelihood of the recorded SDE steps, and the KL to ``reference``.

    ``records_by_step`` maps a step to ``(x, x_next)`` stacked over patches.
    ``reference`` maps a step to the reference policy's step means.
    """
    import torch

    log_probs, kls, means = [], [], {}
    for step, (x, x_next) in sorted(records_by_step.items()):
        t, t_next = span[step - 1], span[step]
        dt = t - t_next
        sigma = sde_sigma(t, noise_level)
        std = sigma * math.sqrt(dt)
        x = x.to(mu.device)
        v = guided_velocity(decoder, x.to(mu.dtype), mu, t, cond, cfg_value).float()
        mean = sde_mean(x, v, t, dt, sigma)
        means[step] = mean.detach()
        target = x_next.to(mu.device)
        log_probs.append((-((target - mean) ** 2) / (2 * std**2) - math.log(std)
                          - 0.5 * math.log(2 * math.pi)).mean())
        if reference is not None:
            kls.append(((mean - reference[step]) ** 2).mean() / (2 * std**2))
    log_prob = torch.stack(log_probs).mean()
    kl = torch.stack(kls).mean() if kls else torch.zeros((), device=mu.device)
    return log_prob, kl, means
