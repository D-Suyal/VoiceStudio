"""indicf5: AI4Bharat's IndicF5 (MIT), zero-shot voice cloning for 11 Indian languages.

An F5-TTS model trained on 1,417 hours of Indian-language speech (Rasa,
IndicTTS, LIMMITS, IndicVoices-R). It runs from a venv of its own (``f5-tts``
pins ``numpy<=1.26.4``, which the app cannot share). The one-click installer
makes that venv under ``DATA_DIR/engines/indicf5/``; the sidecar (``main.py``)
downloads the pinned weights into the shared Hugging Face cache on first use.
The weights are gated: accept the terms on the model page and add a Hugging
Face token in Settings → Credentials first.

IndicF5 always clones: every request needs a reference clip **and** its exact
transcript. It has no emotion control of its own; Lingo gives a line its
emotion by cloning from the voice's clip recorded in that emotion
(``lingo/taxonomies/emotion_map.v1.json``).
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import TYPE_CHECKING

from services.subprocess_backend import SubprocessBackend

if TYPE_CHECKING:
    import torch  # noqa: F401

VENV_ENV_VAR = "OMNIVOICE_INDICF5_DIR"

#: ISO codes IndicF5 was trained on.
LANGUAGES = ["as", "bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"]


def own_venv_python() -> "Path | None":
    from services.sidecar_install import engine_venv_python

    return engine_venv_python(VENV_ENV_VAR)


class IndicF5Backend(SubprocessBackend):
    """IndicF5 in a sidecar on its own venv."""

    id = "indicf5"
    display_name = "IndicF5 (AI4Bharat, 11 Indian languages, voice cloning, MIT)"
    supports_voice_design = False  # strictly reference cloning
    supports_float_transport = True
    supports_generation_seed = True
    # Flow-matching steps and classifier-free guidance, as F5-TTS names them
    # nfe_step and cfg_strength (main.py clamps both).
    supports_num_step = True
    supports_guidance_scale = True
    num_step_range = (8, 64)
    gpu_compat = ("cuda", "cpu")
    _DEFAULT_SAMPLE_RATE = 24_000
    # The whole clip conditions the output; longer clips are refused (main.py).
    max_ref_seconds = 15.0
    ref_strategy = "full"

    @classmethod
    def is_available(cls) -> tuple[bool, str]:
        if own_venv_python() is None:
            return False, "IndicF5 is not installed. Install it from Model Catalogue."
        return True, "ready"

    @classmethod
    def venv_python(cls) -> Path:
        py = own_venv_python()
        if py is None:
            raise RuntimeError("IndicF5's environment is missing. Reinstall it from Model Catalogue.")
        return py

    @classmethod
    def sidecar_script(cls) -> Path:
        return Path(__file__).resolve().parent / "main.py"

    @classmethod
    def sidecar_python_hint(cls) -> "Path | None":
        return own_venv_python()

    @property
    def recv_timeout_s(self) -> float:
        # The first load downloads about 1.4 GB; the sidecar heartbeats meanwhile.
        try:
            v = float(os.environ.get("OMNIVOICE_INDICF5_RECV_TIMEOUT_S", "900"))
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
        return list(LANGUAGES)

    def generate(self, text: str, **kw) -> "torch.Tensor":
        """kwargs honoured: ``ref_audio`` and ``ref_text`` (both required),
        ``language``, ``seed``, ``num_step``, ``guidance_scale``, ``speed``."""
        if not kw.get("ref_audio"):
            raise ValueError("IndicF5 clones a voice: choose a voice with a reference clip.")
        if not str(kw.get("ref_text") or "").strip():
            raise ValueError(
                "IndicF5 needs the exact words spoken in the voice's reference clip. "
                "Add the transcript to the voice and generate again."
            )
        forwarded: dict = {"ref_audio": kw["ref_audio"], "ref_text": str(kw["ref_text"]).strip()}
        if kw.get("language"):
            forwarded["language"] = kw["language"]
        if kw.get("seed") is not None:
            forwarded["seed"] = int(kw["seed"])
        for key in ("num_step", "guidance_scale", "speed"):
            if kw.get(key) is not None:
                forwarded[key] = kw[key]
        return super().generate(text, **forwarded)


__all__ = ["IndicF5Backend", "LANGUAGES", "VENV_ENV_VAR", "own_venv_python"]
