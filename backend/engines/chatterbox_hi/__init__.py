"""chatterbox-hi: Chatterbox Multilingual V3's Hindi pack (Resemble AI, MIT).

A dedicated Hindi finetune of Chatterbox Multilingual V3 (0.5B), run from a
venv of its own (``chatterbox-tts`` pins a torch and transformers the app
cannot share). The one-click installer makes that venv under
``DATA_DIR/engines/chatterbox-hi/``; the sidecar (``main.py``) downloads the
pinned weights into the shared Hugging Face cache on first use.

Emotion is graded: ``/generate``'s ``emo_alpha`` (0-1, set by a line's
``emotion``) becomes Chatterbox's ``exaggeration``, and ``cfg_weight`` follows
it down as Resemble recommends for expressive speech. Every file carries
Resemble's inaudible Perth watermark unless the Lingo setting
``chatterbox_watermark`` turns it off. Upstream is retired research (August
2026); the install and the weights are pinned for good.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import TYPE_CHECKING

from services.subprocess_backend import SubprocessBackend

if TYPE_CHECKING:
    import torch  # noqa: F401

VENV_ENV_VAR = "OMNIVOICE_CHATTERBOX_HI_DIR"

#: exaggeration = EXAGGERATION_FLOOR + EXAGGERATION_SPAN * emo_alpha, so
#: /generate's default span strength (0.6) lands on a lively 1.0 and alpha 0.2
#: on Chatterbox's own default of 0.5.
EXAGGERATION_FLOOR = 0.25
EXAGGERATION_SPAN = 1.25
DEFAULT_EXAGGERATION = 0.5


def alpha_to_exaggeration(alpha: float) -> float:
    return round(EXAGGERATION_FLOOR + EXAGGERATION_SPAN * min(1.0, max(0.0, float(alpha))), 3)


def exaggeration_to_alpha(exaggeration: float) -> float:
    """Inverse of :func:`alpha_to_exaggeration`, clamped to emo_alpha's 0-1."""
    alpha = (float(exaggeration) - EXAGGERATION_FLOOR) / EXAGGERATION_SPAN
    return round(min(1.0, max(0.0, alpha)), 3)


def cfg_weight_for(exaggeration: float) -> float:
    """Lower guidance as delivery gets more expressive (Resemble's tip: about
    0.3 for dramatic speech, 0.5 by default); 0.5 at or below the default."""
    return round(min(0.5, max(0.3, 0.5 - 0.5 * (exaggeration - DEFAULT_EXAGGERATION))), 3)


def own_venv_python() -> "Path | None":
    from services.sidecar_install import engine_venv_python

    return engine_venv_python(VENV_ENV_VAR)


def _watermark_enabled() -> bool:
    try:
        from lingo.core import settings

        return bool(settings.get("chatterbox_watermark"))
    except Exception:  # noqa: BLE001 — unreadable settings keep the watermark on
        return True


class ChatterboxHindiBackend(SubprocessBackend):
    """Chatterbox Multilingual V3 Hindi pack in a sidecar on its own venv."""

    id = "chatterbox-hi"
    display_name = "Chatterbox Hindi (Multilingual V3 Hindi pack, graded emotion, MIT)"
    supports_voice_design = False
    supports_num_step = False
    supports_guidance_scale = False
    supports_float_transport = True
    # Sampling is stochastic; the sidecar seeds its own torch per request.
    supports_generation_seed = True
    # Graded emotion through emo_alpha. emo_text / emo_vector carry no meaning
    # for Chatterbox and are ignored.
    supports_emotion = True
    gpu_compat = ("cuda", "cpu")
    _DEFAULT_SAMPLE_RATE = 24_000
    # The decoder conditions on the first 10 s of the clip, the encoder on 6 s.
    max_ref_seconds = 10.0
    ref_strategy = "head"

    @classmethod
    def is_available(cls) -> tuple[bool, str]:
        if own_venv_python() is None:
            return False, "Chatterbox Hindi is not installed. Install it from Model Catalogue."
        return True, "ready"

    @classmethod
    def venv_python(cls) -> Path:
        py = own_venv_python()
        if py is None:
            raise RuntimeError(
                "Chatterbox Hindi's environment is missing. Reinstall it from Model Catalogue."
            )
        return py

    @classmethod
    def sidecar_script(cls) -> Path:
        return Path(__file__).resolve().parent / "main.py"

    @classmethod
    def sidecar_python_hint(cls) -> "Path | None":
        return own_venv_python()

    @property
    def recv_timeout_s(self) -> float:
        # The first load downloads about 3.3 GB; the sidecar heartbeats meanwhile.
        try:
            v = float(os.environ.get("OMNIVOICE_CHATTERBOX_HI_RECV_TIMEOUT_S", "900"))
        except (TypeError, ValueError):
            return 900.0
        if not math.isfinite(v):
            return 900.0
        return max(30.0, v)

    @property
    def sample_rate(self) -> int:
        return self._DEFAULT_SAMPLE_RATE

    @property
    def supported_languages(self) -> list[str]:
        return ["hi"]

    def generate(self, text: str, **kw) -> "torch.Tensor":
        """kwargs honoured: ``ref_audio``, ``language``, ``seed``, ``emo_alpha``."""
        forwarded: dict = {}
        for key in ("ref_audio", "language"):
            if kw.get(key):
                forwarded[key] = kw[key]
        if kw.get("seed") is not None:
            forwarded["seed"] = int(kw["seed"])
        alpha = kw.get("emo_alpha")
        exaggeration = (
            alpha_to_exaggeration(alpha) if alpha is not None else DEFAULT_EXAGGERATION
        )
        forwarded["exaggeration"] = exaggeration
        forwarded["cfg_weight"] = cfg_weight_for(exaggeration)
        forwarded["watermark"] = _watermark_enabled()
        return super().generate(text, **forwarded)


__all__ = [
    "ChatterboxHindiBackend",
    "VENV_ENV_VAR",
    "alpha_to_exaggeration",
    "cfg_weight_for",
    "exaggeration_to_alpha",
    "own_venv_python",
]
