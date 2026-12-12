"""indicf5 sidecar: AI4Bharat's IndicF5 (MIT weights), own venv.

Launched as ``<engine venv python> main.py`` by IndicF5Backend. It imports
nothing from the app: the venv holds ``f5-tts`` and what it depends on, so this
file must stay importable with the standard library plus those.

IndicF5 is an F5-TTS model trained on Indian languages. Its model card loads
it with ``trust_remote_code`` and a copy of F5-TTS that carries no licence
file; this sidecar runs neither. It builds the same network with the MIT
``f5-tts`` 0.3.4 package from PyPI, whose model code matches the one IndicF5
was trained with, and loads ``model.safetensors`` at a pinned revision. That
file also holds the Vocos vocoder weights (MIT, charactr/vocos-mel-24khz);
the vocoder's architecture comes from VOCOS_CONFIG below, so nothing else is
downloaded. No code from the model repository runs.

Inference is IndicF5's own: float32, F5-TTS's reference preprocessing (edges
trimmed), 32 flow steps, then pauses longer than a second are shortened as
IndicF5's ``remove_sil`` does. A reference transcript is required; F5-TTS
would otherwise download a Whisper model to make one. Clips longer than
MAX_REF_SECONDS are refused: F5-TTS would cut the audio but keep the whole
transcript, and the mismatch garbles the start of every take.

Wire protocol: length-prefixed JSON over stdio, identical to the other
sidecars. A ``ready`` frame comes first, then one ``audio`` (or ``error``)
frame per ``synthesize``, with ``progress`` frames while a cold load runs.
"""
from __future__ import annotations

import base64
import contextlib
import json
import os
import re
import struct
import sys
import tempfile
import threading
import time
import traceback

# Mirrors services/subprocess_backend.py::MAX_FRAME_BYTES.
MAX_FRAME_BYTES = 64 * 1024 * 1024
SAMPLE_RATE = 24_000

REPO_ID = "ai4bharat/IndicF5"
REVISION = "fb652a96e508091045890dae5bb99fe511facbcf"
WEIGHTS = "model.safetensors"
VOCAB = "checkpoints/vocab.txt"
#: Key prefixes in model.safetensors (the model card's wrapper compiled both).
MODEL_PREFIX = "ema_model._orig_mod."
VOCODER_PREFIX = "vocoder._orig_mod."
#: F5-TTS Base, as IndicF5's model card builds it.
DIT_CONFIG = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)
#: charactr/vocos-mel-24khz config.yaml at 0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21.
VOCOS_CONFIG = """\
feature_extractor:
  class_path: vocos.feature_extractors.MelSpectrogramFeatures
  init_args:
    sample_rate: 24000
    n_fft: 1024
    hop_length: 256
    n_mels: 100
    padding: center

backbone:
  class_path: vocos.models.VocosBackbone
  init_args:
    input_channels: 100
    dim: 512
    intermediate_dim: 1536
    num_layers: 8

head:
  class_path: vocos.heads.ISTFTHead
  init_args:
    dim: 512
    n_fft: 1024
    hop_length: 256
    padding: center
"""

#: F5-TTS conditions on reference + output together within about 25 s.
MAX_REF_SECONDS = 15.0
NFE_RANGE = (8, 64)
CFG_RANGE = (0.5, 5.0)
SPEED_RANGE = (0.5, 2.0)

_HEARTBEAT_S = 5.0
_URL_RE = re.compile(r"^[a-z][a-z0-9+.\-]*://", re.IGNORECASE)
_TRANSIENT_MARKERS = (
    "connection", "timed out", "timeout", "peer closed", "incomplete",
    "remoteprotocolerror", "temporarily unavailable",
)

_MODEL = None
_REF: dict = {"key": None, "audio": None, "text": None}

_send_lock = threading.Lock()


def _send(stream, obj: dict) -> None:
    body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    with _send_lock:
        stream.write(struct.pack("!I", len(body)))
        stream.write(body)
        stream.flush()


def _recv(stream):
    header = stream.read(4)
    if len(header) < 4:
        return None
    (n,) = struct.unpack("!I", header)
    if n > MAX_FRAME_BYTES:
        raise IOError(f"frame too large: {n}")
    body = bytearray()
    while len(body) < n:
        chunk = stream.read(n - len(body))
        if not chunk:
            raise IOError("short read")
        body.extend(chunk)
    return json.loads(bytes(body).decode("utf-8"))


def _measure_vram_mb() -> float:
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available():
            return float(torch.cuda.memory_allocated()) / (1024 * 1024)
    except Exception:  # noqa: BLE001 — a probe, never fatal
        pass
    return 0.0


@contextlib.contextmanager
def _heartbeating(stdout, stage: str):
    """Progress frames while a long call runs, so the parent's watchdog stays armed."""
    stop = threading.Event()

    def _beat() -> None:
        pct = 1
        while not stop.wait(_HEARTBEAT_S):
            pct = min(pct + 1, 99)
            _send(stdout, {"op": "progress", "stage": stage, "percent": pct})

    thread = threading.Thread(target=_beat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=_HEARTBEAT_S + 1)


def _with_retries(load):
    try:
        attempts = max(1, int(os.environ.get("OMNIVOICE_MODEL_LOAD_RETRIES", "3")))
    except ValueError:
        attempts = 3
    for attempt in range(1, attempts + 1):
        try:
            return load()
        except Exception as exc:  # noqa: BLE001 — classified below
            text = f"{type(exc).__name__}: {exc}".lower()
            if attempt == attempts or not any(m in text for m in _TRANSIENT_MARKERS):
                raise
            time.sleep(2.0 * attempt)
    raise AssertionError("unreachable")


def _fetch() -> dict[str, str]:
    """Local paths of the weights and vocabulary at the pinned revision."""
    from huggingface_hub import hf_hub_download

    return {name: hf_hub_download(repo_id=REPO_ID, filename=name, revision=REVISION)
            for name in (WEIGHTS, VOCAB)}


def _device() -> str:
    """CUDA when this torch build can run kernels on the GPU, else CPU."""
    forced = os.environ.get("OMNIVOICE_INDICF5_DEVICE", "").strip()
    if forced:
        return forced
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    try:
        (torch.zeros(1, device="cuda") + 1).item()
    except Exception as exc:  # noqa: BLE001 — e.g. "no kernel image" on an old GPU
        print(f"indicf5: CUDA unusable ({exc}); running on CPU.", file=sys.stderr)
        return "cpu"
    return "cuda"


def split_state(state: dict) -> tuple[dict, dict]:
    """The model's and the vocoder's tensors, prefixes removed."""
    model = {k[len(MODEL_PREFIX):]: v for k, v in state.items() if k.startswith(MODEL_PREFIX)}
    vocoder = {k[len(VOCODER_PREFIX):]: v for k, v in state.items() if k.startswith(VOCODER_PREFIX)}
    if not model or not vocoder:
        raise RuntimeError(
            f"{WEIGHTS} does not hold the expected weights "
            f"({len(model)} model and {len(vocoder)} vocoder tensors)"
        )
    return model, vocoder


def _load_strict(module, state: dict, what: str) -> None:
    """Load ``state``; a missing learned weight is fatal, a missing buffer
    (mel filter banks and windows, rebuilt from the config) is not."""
    result = module.load_state_dict(state, strict=False)
    learned = {name for name, _ in module.named_parameters()}
    missing = [k for k in result.missing_keys if k in learned]
    if missing or result.unexpected_keys:
        raise RuntimeError(
            f"{what} weights do not fit: missing {missing[:5]}, unexpected {result.unexpected_keys[:5]}"
        )


def _build(paths: dict[str, str], device: str):
    import torch
    from f5_tts.model import CFM, DiT
    from f5_tts.model.utils import get_tokenizer
    from safetensors.torch import load_file
    from vocos import Vocos

    model_state, vocoder_state = split_state(load_file(paths[WEIGHTS]))
    vocab_char_map, vocab_size = get_tokenizer(paths[VOCAB], "custom")
    model = CFM(
        transformer=DiT(**DIT_CONFIG, text_num_embeds=vocab_size, mel_dim=100),
        mel_spec_kwargs=dict(n_fft=1024, hop_length=256, win_length=1024, n_mel_channels=100,
                             target_sample_rate=SAMPLE_RATE, mel_spec_type="vocos"),
        odeint_kwargs=dict(method="euler"),
        vocab_char_map=vocab_char_map,
    )
    _load_strict(model, model_state, "IndicF5")
    model = model.to(device=device, dtype=torch.float32).eval()

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as handle:
        handle.write(VOCOS_CONFIG)
    try:
        vocoder = Vocos.from_hparams(handle.name)
    finally:
        os.unlink(handle.name)
    _load_strict(vocoder, vocoder_state, "Vocos")
    vocoder = vocoder.to(device).eval()
    return {"model": model, "vocoder": vocoder, "device": device}


def _load_model(stdout):
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    _send(stdout, {"op": "progress", "stage": "loading_model", "percent": 0})
    with _heartbeating(stdout, "loading_model"):
        paths = _with_retries(_fetch)
        _MODEL = _build(paths, _device())
    _send(stdout, {"op": "progress", "stage": "loading_model", "percent": 100})
    return _MODEL


def _file_key(path: str, text: str) -> str:
    import hashlib

    digest = hashlib.sha256(text.encode("utf-8"))
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _reference(ref_audio: str, ref_text: str) -> tuple[str, str]:
    """F5-TTS's prepared clip and transcript, once per distinct pair (the
    parent's copy is a fresh temporary file each time, so the key is content)."""
    from f5_tts.infer.utils_infer import preprocess_ref_audio_text

    key = _file_key(ref_audio, ref_text)
    if key != _REF["key"]:
        check_reference_length(ref_audio)
        if _REF["audio"]:
            with contextlib.suppress(OSError):
                os.unlink(_REF["audio"])
        audio, text = preprocess_ref_audio_text(ref_audio, ref_text, clip_short=False, show_info=_quiet)
        _REF.update(key=key, audio=audio, text=text)
    return _REF["audio"], _REF["text"]


def check_reference_length(path: str) -> None:
    import soundfile

    seconds = soundfile.info(path).duration
    if seconds > MAX_REF_SECONDS:
        raise ValueError(
            f"IndicF5 uses reference clips up to {MAX_REF_SECONDS:.0f} seconds; this one is "
            f"{seconds:.1f} s. Use a shorter clip (5-12 s works best) with its exact transcript."
        )


def _quiet(*_args, **_kwargs) -> None:
    return None


#: Highest sample value a take may reach (-0.5 dBFS).
PEAK_CEILING = 10 ** (-0.5 / 20)


def within_full_scale(wave):
    """The take turned down as a whole when it overshoots full scale.

    F5-TTS matches the reference clip's loudness, and from a loud clip the
    vocoder's float output goes past ±1. Converting that to PCM clipped every
    peak; one gain for the whole take keeps the waveform's shape instead.
    """
    import numpy as np

    wave = np.asarray(wave, dtype=np.float32)
    peak = float(np.max(np.abs(wave))) if wave.size else 0.0
    if peak > PEAK_CEILING:
        wave = wave * (PEAK_CEILING / peak)
    return wave


def shorten_pauses(wave, rate: int = SAMPLE_RATE):
    """IndicF5's ``remove_sil``: pauses over 1 s become 1 s (0.5 s kept on each
    side of speech), as its model card's wrapper does after generation."""
    import numpy as np
    from pydub import AudioSegment, silence

    pcm = (np.clip(np.asarray(wave, dtype=np.float32), -1.0, 1.0) * 32767.0).astype("<i2")
    segment = AudioSegment(pcm.tobytes(), frame_rate=rate, sample_width=2, channels=1)
    parts = silence.split_on_silence(segment, min_silence_len=1000, silence_thresh=-50,
                                     keep_silence=500, seek_step=10)
    if not parts:
        return np.asarray(wave, dtype=np.float32)
    joined = sum(parts, AudioSegment.silent(duration=0, frame_rate=rate))
    return np.frombuffer(joined.raw_data, dtype="<i2").astype(np.float32) / 32767.0


def _to_pcm_b64(wav, audio_format: str) -> tuple[str, int]:
    import numpy as np

    if hasattr(wav, "detach"):
        wav = wav.detach().float().cpu().numpy()
    arr = np.clip(np.asarray(wav, dtype=np.float32).squeeze(), -1.0, 1.0)
    if arr.ndim > 1:
        raise ValueError(f"expected mono audio, got shape {arr.shape}")
    if audio_format not in ("s16le", "f32le"):
        raise ValueError("Unsupported audio transport format")
    pcm = (arr.astype("<f4").tobytes() if audio_format == "f32le"
           else (arr * 32767.0).astype("<i2").tobytes())
    return base64.b64encode(pcm).decode("ascii"), int(arr.shape[-1])


def _number(msg: dict, key: str, default: float, bounds: tuple[float, float]) -> float:
    try:
        value = float(msg.get(key, default))
    except (TypeError, ValueError):
        return default
    if value != value:  # NaN
        return default
    return min(bounds[1], max(bounds[0], value))


def _handle_synthesize(msg: dict, stdout) -> None:
    text = msg.get("text")
    if not text or not isinstance(text, str):
        raise ValueError("synthesize: missing or non-string 'text'")
    ref_audio = msg.get("ref_audio") or None
    if not ref_audio:
        raise ValueError("IndicF5 clones a voice: a reference clip is required.")
    if _URL_RE.match(str(ref_audio)):
        raise ValueError("ref_audio must be a local file path; URLs are not accepted (local-first).")
    ref_text = str(msg.get("ref_text") or "").strip()
    if not ref_text:
        raise ValueError(
            "IndicF5 needs the exact words spoken in the reference clip. "
            "Add the transcript to the voice and generate again."
        )
    loaded = _load_model(stdout)
    import torch
    from f5_tts.infer.utils_infer import infer_process

    clip, clip_text = _reference(ref_audio, ref_text)
    if msg.get("seed") is not None:
        seed = int(msg["seed"])
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    with _heartbeating(stdout, "generating"), torch.inference_mode():
        wave, _rate, _spec = infer_process(
            clip, clip_text, text, loaded["model"], loaded["vocoder"],
            mel_spec_type="vocos", show_info=_quiet, progress=_NoProgress,
            nfe_step=int(_number(msg, "num_step", 32, NFE_RANGE)),
            cfg_strength=_number(msg, "guidance_scale", 2.0, CFG_RANGE),
            speed=_number(msg, "speed", 1.0, SPEED_RANGE),
            device=loaded["device"],
        )
    wave = within_full_scale(wave)
    if msg.get("remove_silence", True):
        wave = shorten_pauses(wave)
    audio_format = msg.get("audio_format", "s16le")
    pcm_b64, n_samples = _to_pcm_b64(wave, audio_format)
    _send(stdout, {
        "op": "audio",
        "audio_pcm_b64": pcm_b64,
        "audio_format": audio_format,
        "sample_rate": SAMPLE_RATE,
        "n_samples": n_samples,
    })


class _NoProgress:
    """Stands in for tqdm: F5-TTS iterates ``progress.tqdm(batches)``."""

    @staticmethod
    def tqdm(iterable, *_args, **_kwargs):
        return iterable


def main() -> int:
    stdin = sys.stdin.buffer
    # Frames go down a private fd; fd 1 points at stderr so library prints
    # (F5-TTS prints its text batches) cannot corrupt the framing (#1428).
    _frame_fd = os.dup(1)
    os.dup2(2, 1)
    stdout = os.fdopen(_frame_fd, "wb")
    _send(stdout, {"op": "ready", "engine": "indicf5", "sample_rate": SAMPLE_RATE})
    while True:
        try:
            msg = _recv(stdin)
        except Exception as exc:  # noqa: BLE001
            _send(stdout, {"op": "error", "stage": "recv", "message": f"{type(exc).__name__}: {exc}",
                           "traceback": traceback.format_exc()})
            return 1
        if msg is None:
            return 0
        op = msg.get("op") if isinstance(msg, dict) else None
        try:
            if op == "ping":
                _send(stdout, {"op": "pong", "vram_mb": _measure_vram_mb()})
            elif op == "synthesize":
                _handle_synthesize(msg, stdout)
            elif op == "shutdown":
                return 0
            else:
                _send(stdout, {"op": "error", "stage": "dispatch", "message": f"unknown op: {op!r}"})
        except Exception as exc:  # noqa: BLE001
            _send(stdout, {"op": "error", "stage": op or "unknown",
                           "message": f"{type(exc).__name__}: {exc}",
                           "traceback": traceback.format_exc()})


if __name__ == "__main__":
    sys.exit(main())
