"""IndicF5: engine contract, install recipe, licence record, sidecar helpers."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi import FastAPI
from fastapi.testclient import TestClient

from engines import indicf5
from lingo.core import paths
from lingo.tts import emotion as emotion_map
from lingo.tts import runner, script
from services.text_normalization import normalize_text

SIDECAR = Path(indicf5.__file__).with_name("main.py")
ROOT = Path(__file__).resolve().parents[2]


def _sidecar():
    spec = importlib.util.spec_from_file_location("indicf5_sidecar", SIDECAR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # stdlib-only at import time
    return module


def _wav(path: Path, seconds: float, sr: int = 24_000, gaps: tuple = ()) -> Path:
    t = np.arange(int(sr * seconds)) / sr
    wave = 0.3 * np.sin(2 * np.pi * 220 * t)
    for start, end in gaps:
        wave[int(start * sr):int(end * sr)] = 0.0
    sf.write(path, wave, sr)
    return path


@pytest.fixture
def backend(monkeypatch):
    sent = {}

    def fake_generate(self, text, **kw):
        sent.clear()
        sent.update(kw, text=text)
        return "wav"

    monkeypatch.setattr(indicf5.SubprocessBackend, "generate", fake_generate)
    return indicf5.IndicF5Backend.__new__(indicf5.IndicF5Backend), sent


def test_generate_forwards_the_clip_its_transcript_and_controls(backend):
    engine, sent = backend
    engine.generate("नमस्ते", ref_audio="r.wav", ref_text="  आज का पाठ  ", seed="7",
                    num_step=16, guidance_scale=2.5, emo_text="excited", instruct="x")
    assert sent["ref_audio"] == "r.wav" and sent["ref_text"] == "आज का पाठ"
    assert sent["seed"] == 7 and sent["num_step"] == 16 and sent["guidance_scale"] == 2.5
    assert "emo_text" not in sent and "instruct" not in sent


@pytest.mark.parametrize("kw", [{}, {"ref_audio": "r.wav"}, {"ref_audio": "r.wav", "ref_text": " "}])
def test_generate_refuses_without_a_clip_and_its_transcript(backend, kw):
    engine, sent = backend
    with pytest.raises(ValueError):
        engine.generate("नमस्ते", **kw)
    assert sent == {}


def test_engine_declares_cloning_only_and_its_languages():
    cls = indicf5.IndicF5Backend
    assert cls.supports_cloning and cls.supports_voice_design is False
    assert cls.supports_emotion is False  # emotion comes from the clip
    assert "hi" in indicf5.LANGUAGES and cls.max_ref_seconds == _sidecar().MAX_REF_SECONDS


def test_engine_is_registered_with_install_hint_and_docs():
    source = (ROOT / "backend/services/tts_backend.py").read_text(encoding="utf-8")
    assert '"indicf5": ("engines.indicf5", "IndicF5Backend")' in source
    assert '"indicf5":              "docs/engines/indicf5.md"' in source
    assert (ROOT / "docs/engines/indicf5.md").is_file()


def test_install_recipe_uses_the_mit_package_not_the_model_cards_copy():
    from services import sidecar_install

    spec = sidecar_install.get_spec("indicf5")
    assert spec.install_args[0] == "f5-tts==0.3.4" and not spec.has_source
    assert spec.torch_pins == ("torch==2.8.0", "torchaudio==2.8.0")
    assert "github.com/ai4bharat" not in " ".join(spec.install_args).lower()
    assert spec.env_var == indicf5.VENV_ENV_VAR


def test_install_constrains_every_dependency_to_numpy_1_compatible_versions():
    """f5-tts caps numpy at 1.26 and pins nothing else; pyarrow 26 (via
    datasets) then broke `import f5_tts`. Every dependency is constrained."""
    from urllib.parse import unquote, urlparse

    from services import sidecar_install

    args = sidecar_install.get_spec("indicf5").install_args
    uri = args[args.index("-c") + 1]
    path = unquote(urlparse(uri).path)
    constraints = Path(path.lstrip("/") if ":" in path[:4] else path)
    pins = dict(line.split("==", 1) for line in constraints.read_text(encoding="utf-8").splitlines()
                if line and not line.startswith("#"))
    assert pins["numpy"] == "1.26.4" and int(pins["pyarrow"].split(".")[0]) < 26
    assert {"datasets", "transformers", "vocos", "pydub", "scipy"} <= set(pins)
    assert not {"torch", "torchaudio", "f5-tts"} & set(pins)  # from torch_pins / the install


def test_sidecar_pins_its_download_and_runs_no_remote_code():
    side = _sidecar()
    assert len(side.REVISION) == 40 and int(side.REVISION, 16) >= 0
    source = SIDECAR.read_text(encoding="utf-8")
    assert source.count("hf_hub_download(") == 1 and "revision=REVISION" in source
    assert "snapshot_download" not in source
    assert "trust_remote_code=True" not in source and "AutoModel" not in source


def test_licence_record_matches_the_sidecar_pin_and_passes_the_gate():
    side = _sidecar()
    data = json.loads((ROOT / "backend/config/model_licenses.json").read_text(encoding="utf-8"))
    record = next(m for m in data["models"] if m["id"] == side.REPO_ID)
    assert record["runtime_revision"] == record["revision"] == side.REVISION
    assert record["engines"] == ["indicf5"] and record["license"] == "mit"
    line = int(record["configured_at"].rsplit(":", 1)[1])
    assert SIDECAR.read_text(encoding="utf-8").splitlines()[line - 1].startswith("REPO_ID = ")

    from services import model_acceptance

    assert model_acceptance.engine_blocked("indicf5") is False


def test_split_state_strips_prefixes_and_refuses_a_foreign_file():
    side = _sidecar()
    model, vocoder = side.split_state({
        "ema_model._orig_mod.transformer.w": 1, "vocoder._orig_mod.head.w": 2, "other": 3,
    })
    assert model == {"transformer.w": 1} and vocoder == {"head.w": 2}
    with pytest.raises(RuntimeError, match="expected weights"):
        side.split_state({"transformer.w": 1})


def test_vocoder_config_is_the_pinned_one():
    side = _sidecar()
    for needle in ("MelSpectrogramFeatures", "n_mels: 100", "num_layers: 8", "ISTFTHead"):
        assert needle in side.VOCOS_CONFIG


def test_sidecar_refuses_a_long_reference(tmp_path):
    side = _sidecar()
    side.check_reference_length(str(_wav(tmp_path / "ok.wav", 12)))
    with pytest.raises(ValueError, match="up to 15 seconds"):
        side.check_reference_length(str(_wav(tmp_path / "long.wav", 16)))


@pytest.mark.parametrize("msg", [{"text": "x"}, {"text": "x", "ref_audio": "r.wav"},
                                 {"text": "x", "ref_audio": "https://a/b.wav", "ref_text": "y"}])
def test_sidecar_rejects_requests_before_loading_the_model(msg):
    side = _sidecar()
    with pytest.raises(ValueError):
        side._handle_synthesize(msg, io.BytesIO())
    assert side._MODEL is None


@pytest.mark.parametrize(("raw", "expected"), [(None, 32), ("x", 32), (200, 64), (1, 8), (float("nan"), 32)])
def test_sidecar_clamps_numbers(raw, expected):
    msg = {} if raw is None else {"num_step": raw}
    assert _sidecar()._number(msg, "num_step", 32, (8, 64)) == expected


def test_an_overshooting_take_is_turned_down_not_clipped():
    """F5-TTS copies a loud reference's level and its float output passes ±1;
    PCM conversion clipped every peak (found on the GPU smoke test)."""
    side = _sidecar()
    wave = np.array([0.0, 0.6, -1.5, 1.2, 0.3], dtype=np.float32)
    out = side.within_full_scale(wave)
    assert float(np.max(np.abs(out))) == pytest.approx(side.PEAK_CEILING, rel=1e-6)
    assert np.allclose(out / out[2], wave / wave[2])  # one gain: the shape is kept
    quiet = np.array([0.1, -0.5], dtype=np.float32)
    assert np.array_equal(side.within_full_scale(quiet), quiet)


def test_shorten_pauses_caps_long_silence_at_one_second():
    side = _sidecar()
    sr = side.SAMPLE_RATE
    t = np.arange(sr * 5) / sr
    wave = 0.3 * np.sin(2 * np.pi * 220 * t)
    wave[sr:sr * 4] = 0.0  # a 3 s pause between two 1 s words
    out = side.shorten_pauses(wave)
    assert 2.9 < len(out) / sr < 3.1  # 1 s + 1 s pause + 1 s
    short = side.shorten_pauses(wave[:sr])  # no long pause: unchanged length
    assert len(short) == sr


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path / "lingo")
    from api.routers import lingo as lingo_router

    app = FastAPI()
    app.include_router(lingo_router.router)
    return TestClient(app, client=("127.0.0.1", 5000))


def test_runner_clones_from_the_clip_of_the_lines_emotion(client, tmp_path):
    assert emotion_map.for_engine("indicf5", "excited", 2).method == "emotion_reference"
    audio = _wav(tmp_path / "clip.wav", 5).read_bytes()
    client.put("/lingo/voices/teacher_1/emotion-refs/excited",
               files={"audio": ("clip.wav", audio, "audio/wav")}, data={"transcript": "वाह, कमाल है!"})
    doc = {"id": "scr_0003", "kind": "generation", "language": "hi-en",
           "lines": [{"id": "l01", "text": "वाह, सही जवाब!", "emotion": "excited", "intensity": 2}]}
    request = runner.RunRequest(script.parse(doc), engine="indicf5", profile_id="teacher_1")
    form, files, meta = runner.build_form(request, request.script.lines[0], normalize_text)
    assert files["ref_audio"].endswith("excited.wav") and form["ref_text"] == "वाह, कमाल है!"
    assert meta["emotion_method"] == "emotion_reference" and "profile_id" not in form
