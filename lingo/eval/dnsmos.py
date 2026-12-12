"""DNSMOS P.835: predicted listener scores for speech, background and overall.

Microsoft's DNSMOS (Reddy et al., ICASSP 2022) predicts the three ITU-T P.835
ratings from 9-second windows of 16 kHz audio. The model file comes from
``microsoft/DNS-Challenge`` (code MIT, other content CC BY 4.0) at a pinned
commit and is checked against its SHA-256 before use. It is downloaded only
when the user installs Lingo's quality checks; scoring itself is offline.

Scoring follows the official ``DNSMOS/dnsmos_local.py`` at the same commit:
windows of 9.01 s with a 1 s hop, the clip repeated to fill one window when
shorter, and the published non-personalised polynomial calibration.
"""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path

import numpy as np

from lingo.core import paths

COMMIT = "6412bc5834c9f18af841c21eb5c5717599258dcc"
URL = f"https://raw.githubusercontent.com/microsoft/DNS-Challenge/{COMMIT}/DNSMOS/DNSMOS/sig_bak_ovr.onnx"
SHA256 = "269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd"
SIZE = 1_157_965
LICENCE = "MIT (code) / CC-BY-4.0 (content), microsoft/DNS-Challenge"
RATE = 16_000
WINDOW_S = 9.01

_P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
_P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
_P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546])

_lock = threading.Lock()
_session = None


class NotInstalled(RuntimeError):
    pass


def model_path() -> Path:
    return paths.models_dir() / "scorers" / "dnsmos" / "sig_bak_ovr.onnx"


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def installed() -> bool:
    path = model_path()
    return path.is_file() and path.stat().st_size == SIZE and _digest(path) == SHA256


def install(fetch=None) -> Path:
    """Download the pinned model; refuses anything but the expected bytes."""
    path = model_path()
    if installed():
        return path
    if fetch is None:
        import httpx

        def fetch(url: str) -> bytes:
            with httpx.Client(timeout=120.0, follow_redirects=True) as client:
                response = client.get(url)
                response.raise_for_status()
                return response.content

    data = fetch(URL)
    if len(data) != SIZE or hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("The downloaded DNSMOS model does not match the pinned file; nothing was installed.")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(path)
    return path


def _get_session():
    global _session
    with _lock:
        if _session is None:
            if not installed():
                raise NotInstalled("The DNSMOS model isn't installed. Install Lingo's quality checks first.")
            import onnxruntime as ort

            _session = ort.InferenceSession(str(model_path()), providers=["CPUExecutionProvider"])
        return _session


def unload() -> None:
    global _session
    with _lock:
        _session = None


def score(audio: np.ndarray) -> dict:
    """``{"sig", "bak", "ovrl"}`` (1-5) for mono 16 kHz ``audio``."""
    session = _get_session()
    audio = np.asarray(audio, dtype=np.float32)
    needed = int(WINDOW_S * RATE)
    if not len(audio):
        raise ValueError("No audio to score.")
    while len(audio) < needed:
        audio = np.concatenate([audio, audio])
    hops = int(np.floor(len(audio) / RATE) - WINDOW_S) + 1
    sig, bak, ovr = [], [], []
    for index in range(hops):
        segment = audio[index * RATE: index * RATE + needed]
        if len(segment) < needed:
            continue
        raw_sig, raw_bak, raw_ovr = session.run(None, {"input_1": segment[np.newaxis, :]})[0][0]
        sig.append(_P_SIG(raw_sig))
        bak.append(_P_BAK(raw_bak))
        ovr.append(_P_OVR(raw_ovr))
    return {"sig": round(float(np.mean(sig)), 3), "bak": round(float(np.mean(bak)), 3),
            "ovrl": round(float(np.mean(ovr)), 3)}
