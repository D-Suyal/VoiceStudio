"""Track 1.5: MOSS-TTS-v1.5 takes are reproducible with a seed."""

from __future__ import annotations

import pytest


def _backend_with_captured_call(monkeypatch) -> tuple[object, dict]:
    import torch

    from engines.moss_tts_v15 import MossTTSV15Backend

    captured: dict = {}

    def fake_super_generate(self, text, **kw):
        captured.update(kw)
        return torch.zeros(1, 8)

    sub = next(c for c in MossTTSV15Backend.__mro__ if c.__name__ == "SubprocessBackend")
    monkeypatch.setattr(sub, "generate", fake_super_generate)
    return MossTTSV15Backend(), captured


def test_moss_declares_and_forwards_the_seed(monkeypatch):
    from services.tts_backend import backend_accepts_seed

    backend, captured = _backend_with_captured_call(monkeypatch)
    assert backend_accepts_seed(backend)
    backend.generate("नमस्ते", seed="1234")
    assert captured["seed"] == 1234


def test_moss_without_a_seed_sends_none(monkeypatch):
    backend, captured = _backend_with_captured_call(monkeypatch)
    backend.generate("नमस्ते")
    assert "seed" not in captured


class _FakeProcessor:
    def build_user_message(self, **kw):
        return kw

    def __call__(self, conversations, mode):
        import torch

        return {"input_ids": torch.zeros(1, 2), "attention_mask": torch.ones(1, 2)}

    def decode(self, outputs):
        class Decoded:
            audio_codes_list = [outputs]

        return [Decoded()]


class _FakeModel:
    def generate(self, **kw):
        import torch

        return torch.rand(1, 4)  # sampled: depends on the RNG state


@pytest.mark.parametrize("seed", [7, 99])
def test_sidecar_seeds_torch_so_takes_repeat(monkeypatch, seed):
    from engines.moss_tts_v15 import main as sidecar

    monkeypatch.setattr(sidecar, "_load_model", lambda stdout: (_FakeProcessor(), _FakeModel(), "cpu", 24000))
    monkeypatch.setattr(sidecar, "_tensor_to_pcm_b64", lambda audio, sr: (audio.tolist(), sr, 4))
    sent: list = []
    monkeypatch.setattr(sidecar, "_send", lambda stream, obj: sent.append(obj))

    for _ in range(2):
        sidecar._handle_synthesize({"text": "नमस्ते", "seed": seed}, stdout=None)
    sidecar._handle_synthesize({"text": "नमस्ते", "seed": seed + 1}, stdout=None)

    first, again, other = (frame["audio_pcm_b64"] for frame in sent)
    assert first == again
    assert first != other
