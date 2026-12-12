"""chatterbox-hi sidecar: Chatterbox Multilingual V3's Hindi pack, own venv.

Launched as ``<engine venv python> main.py`` by ChatterboxHindiBackend. It
imports nothing from the app: the venv holds ``chatterbox-tts`` and what it
depends on, so this file must stay importable with the standard library plus
those.

Loading follows Resemble AI's own Hindi demo (the Space
ResembleAI/Chatterbox-Multilingual-TTS-hi): the Hindi T3 and the v3 S3Gen come
from the Hindi repository, the voice encoder and text tokenizer from the base
repository. ``chatterbox-tts`` 0.1.7's own loaders only know the base V2 files,
so this module assembles the model from its parts. Every download is pinned to
a reviewed revision; the upstream project is retired (August 2026), so these
revisions are what we run for good.

Wire protocol: length-prefixed JSON over stdio, identical to the other
sidecars. A ``ready`` frame comes first, then one ``audio`` (or ``error``)
frame per ``synthesize``, with ``progress`` frames while a cold load runs.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import re
import struct
import sys
import threading
import time
import traceback

# Mirrors services/subprocess_backend.py::MAX_FRAME_BYTES.
MAX_FRAME_BYTES = 64 * 1024 * 1024
SAMPLE_RATE = 24_000
LANGUAGE_ID = "hi"

BASE_REPO_ID = "ResembleAI/chatterbox"
BASE_REVISION = "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18"
BASE_FILES = ("ve.pt", "grapheme_mtl_merged_expanded_v1.json", "conds.pt")
HINDI_REPO_ID = "ResembleAI/Chatterbox-Multilingual-hi"
HINDI_REVISION = "82ca71273cc2a9ab19efdf8315f865c1a5af0ee7"
HINDI_T3 = "t3_hi.safetensors"
HINDI_S3GEN = "s3gen_v3.pt"
#: The multilingual text vocabulary the Hindi T3 was trained with.
T3_TEXT_VOCAB_SIZE = 2454

_HEARTBEAT_S = 5.0
_URL_RE = re.compile(r"^[a-z][a-z0-9+.\-]*://", re.IGNORECASE)
_TRANSIENT_MARKERS = (
    "connection", "timed out", "timeout", "peer closed", "incomplete",
    "remoteprotocolerror", "temporarily unavailable",
)

_MODEL = None
_COND_KEY: str | None = None
_BUILTIN = None
_PERTH = None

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
    """Local paths of every checkpoint file, downloaded at the pinned revisions."""
    from huggingface_hub import hf_hub_download

    paths = {
        name: hf_hub_download(repo_id=BASE_REPO_ID, filename=name, revision=BASE_REVISION)
        for name in BASE_FILES
    }
    for name in (HINDI_T3, HINDI_S3GEN):
        paths[name] = hf_hub_download(repo_id=HINDI_REPO_ID, filename=name, revision=HINDI_REVISION)
    return paths


def _device() -> str:
    """CUDA when this torch build can run kernels on the GPU, else CPU."""
    forced = os.environ.get("OMNIVOICE_CHATTERBOX_HI_DEVICE", "").strip()
    if forced:
        return forced
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    try:
        (torch.zeros(1, device="cuda") + 1).item()
    except Exception as exc:  # noqa: BLE001 — e.g. "no kernel image" on an old GPU
        print(f"chatterbox-hi: CUDA unusable ({exc}); running on CPU.", file=sys.stderr)
        return "cpu"
    return "cuda"


def _tokenizer(vocab_path: str):
    """The multilingual tokenizer without its Chinese converter.

    MTLTokenizer's constructor downloads Cangjie5_TC.json from the base
    repository's unpinned main branch, and only Chinese text uses it.
    """
    from chatterbox.models.tokenizers import MTLTokenizer
    from tokenizers import Tokenizer

    tok = MTLTokenizer.__new__(MTLTokenizer)
    tok.tokenizer = Tokenizer.from_file(vocab_path)
    tok.cangjie_converter = None
    tok.check_vocabset_sot_eot()
    return tok


def _s3gen(path: str, map_location):
    """S3Gen from the v3 checkpoint, built to match its keys.

    A meanflow decoder carries ``time_embed_mixer`` weights. Loaded with
    strict=False, as upstream's own loaders do; key mismatches are reported.
    """
    import torch
    from chatterbox.models.s3gen import S3Gen

    state = torch.load(path, map_location=map_location, weights_only=True)
    meanflow = any("time_embed_mixer" in key for key in state)
    model = S3Gen(meanflow=meanflow)
    result = model.load_state_dict(state, strict=False)
    print(
        f"chatterbox-hi: s3gen meanflow={meanflow} missing={len(result.missing_keys)} "
        f"unexpected={len(result.unexpected_keys)} "
        f"{result.missing_keys[:5]} {result.unexpected_keys[:5]}",
        file=sys.stderr,
    )
    return model


def _build(paths: dict[str, str], device: str):
    import torch
    from chatterbox.models.t3 import T3
    from chatterbox.models.t3.modules.t3_config import T3Config
    from chatterbox.models.voice_encoder import VoiceEncoder
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS, Conditionals
    from safetensors.torch import load_file

    map_location = torch.device("cpu") if device in ("cpu", "mps") else None
    ve = VoiceEncoder()
    ve.load_state_dict(torch.load(paths["ve.pt"], map_location=map_location, weights_only=True))
    ve.to(device).eval()

    t3 = T3(T3Config(text_tokens_dict_size=T3_TEXT_VOCAB_SIZE))
    state = load_file(paths[HINDI_T3])
    if "model" in state:
        state = state["model"][0]
    t3.load_state_dict(state)
    t3.to(device).eval()

    s3gen = _s3gen(paths[HINDI_S3GEN], map_location)
    s3gen.to(device).eval()

    conds = Conditionals.load(paths["conds.pt"], map_location=map_location).to(device)
    return ChatterboxMultilingualTTS(
        t3, s3gen, ve, _tokenizer(paths["grapheme_mtl_merged_expanded_v1.json"]), device,
        conds=conds,
    )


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


class _NoWatermark:
    @staticmethod
    def apply_watermark(wav, sample_rate=None, **_):
        return wav


def _file_key(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _conditionals(model, ref_audio: str | None, exaggeration: float) -> None:
    """Prepare the voice once per distinct clip (the parent's copy is a fresh
    temporary file each time, so the key is its content). Without a clip the
    built-in voice from conds.pt is restored. generate() itself applies a
    changed exaggeration to prepared conditionals."""
    global _COND_KEY, _BUILTIN
    if _BUILTIN is None:
        _BUILTIN = model.conds
    if not ref_audio:
        model.conds, _COND_KEY = _BUILTIN, None
        return
    key = _file_key(ref_audio)
    if key != _COND_KEY:
        model.prepare_conditionals(ref_audio, exaggeration=exaggeration)
        _COND_KEY = key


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


def _number(msg: dict, key: str, default: float, low: float, high: float) -> float:
    try:
        value = float(msg.get(key, default))
    except (TypeError, ValueError):
        return default
    return min(high, max(low, value))


def _handle_synthesize(msg: dict, stdout) -> None:
    text = msg.get("text")
    if not text or not isinstance(text, str):
        raise ValueError("synthesize: missing or non-string 'text'")
    ref_audio = msg.get("ref_audio") or None
    if ref_audio and _URL_RE.match(str(ref_audio)):
        raise ValueError("ref_audio must be a local file path; URLs are not accepted (local-first).")
    model = _load_model(stdout)
    exaggeration = _number(msg, "exaggeration", 0.5, 0.25, 2.0)
    cfg_weight = _number(msg, "cfg_weight", 0.5, 0.0, 1.0)
    _conditionals(model, ref_audio, exaggeration)
    # The model builds its Perth watermarker once; keep it for later requests.
    global _PERTH
    if _PERTH is None:
        _PERTH = model.watermarker
    model.watermarker = _NoWatermark() if msg.get("watermark") is False else _PERTH
    import torch

    if msg.get("seed") is not None:
        torch.manual_seed(int(msg["seed"]))
    with _heartbeating(stdout, "generating"):
        wav = model.generate(
            text, language_id=LANGUAGE_ID, exaggeration=exaggeration, cfg_weight=cfg_weight,
        )
    audio_format = msg.get("audio_format", "s16le")
    pcm_b64, n_samples = _to_pcm_b64(wav, audio_format)
    _send(stdout, {
        "op": "audio",
        "audio_pcm_b64": pcm_b64,
        "audio_format": audio_format,
        "sample_rate": SAMPLE_RATE,
        "n_samples": n_samples,
        "watermarked": not isinstance(model.watermarker, _NoWatermark),
    })


def main() -> int:
    stdin = sys.stdin.buffer
    # Frames go down a private fd; fd 1 points at stderr so library prints
    # (tqdm, native torch output) cannot corrupt the framing (#1428).
    _frame_fd = os.dup(1)
    os.dup2(2, 1)
    stdout = os.fdopen(_frame_fd, "wb")
    _send(stdout, {"op": "ready", "engine": "chatterbox-hi", "sample_rate": SAMPLE_RATE})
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
