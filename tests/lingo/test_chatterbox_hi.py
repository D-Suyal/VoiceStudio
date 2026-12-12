"""Chatterbox Hindi: emotion mapping, watermark setting, install recipe, sidecar helpers."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from engines import chatterbox_hi
from lingo.core import paths, settings
from lingo.tts import runner, script
from services.text_normalization import normalize_text

SIDECAR = Path(chatterbox_hi.__file__).with_name("main.py")


@pytest.fixture
def lingo_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path / "lingo")
    return tmp_path / "lingo"


def _sidecar():
    spec = importlib.util.spec_from_file_location("chatterbox_hi_sidecar", SIDECAR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # stdlib-only at import time
    return module


@pytest.mark.parametrize("exaggeration", [0.25, 0.4, 0.5, 0.8, 1.0, 1.5])
def test_alpha_round_trips_to_exaggeration(exaggeration):
    alpha = chatterbox_hi.exaggeration_to_alpha(exaggeration)
    assert 0.0 <= alpha <= 1.0
    assert chatterbox_hi.alpha_to_exaggeration(alpha) == pytest.approx(exaggeration, abs=0.002)


def test_cfg_weight_drops_as_delivery_gets_expressive():
    assert chatterbox_hi.cfg_weight_for(0.45) == 0.5
    assert chatterbox_hi.cfg_weight_for(0.8) == 0.35
    assert chatterbox_hi.cfg_weight_for(1.5) == 0.3  # floor


def test_generate_forwards_mapped_controls_and_watermark(lingo_dir, monkeypatch):
    sent = {}

    def fake_generate(self, text, **kw):
        sent.update(kw, text=text)
        return "wav"

    monkeypatch.setattr(chatterbox_hi.SubprocessBackend, "generate", fake_generate)
    backend = chatterbox_hi.ChatterboxHindiBackend.__new__(chatterbox_hi.ChatterboxHindiBackend)
    backend.generate("नमस्ते", emo_alpha=0.6, emo_text="excited", seed="7", ref_audio="r.wav")
    assert sent["exaggeration"] == 1.0 and sent["cfg_weight"] == 0.3
    assert sent["seed"] == 7 and sent["watermark"] is True and "emo_text" not in sent
    settings.update({"chatterbox_watermark": False})
    backend.generate("नमस्ते")
    assert sent["exaggeration"] == 0.5 and sent["watermark"] is False


def test_settings_validate_and_persist(lingo_dir):
    assert settings.get("chatterbox_watermark") is True  # config/lingo.json default
    with pytest.raises(settings.InvalidSetting):
        settings.update({"chatterbox_watermark": 1})
    with pytest.raises(settings.InvalidSetting):
        settings.update({"nope": True})
    assert settings.update({"chatterbox_watermark": False})["chatterbox_watermark"] is False


def test_settings_routes(lingo_dir):
    from api.routers import lingo as lingo_router

    app = FastAPI()
    app.include_router(lingo_router.router)
    client = TestClient(app, client=("127.0.0.1", 5000))
    listed = client.get("/lingo/settings").json()["settings"]
    assert listed[0]["key"] == "chatterbox_watermark" and listed[0]["value"] is True
    assert client.put("/lingo/settings", json={"chatterbox_watermark": "no"}).status_code == 422
    changed = client.put("/lingo/settings", json={"chatterbox_watermark": False}).json()
    assert changed["settings"][0]["value"] is False


def test_runner_sends_graded_emotion(lingo_dir):
    doc = {"id": "scr_0003", "kind": "generation", "language": "hi-en",
           "lines": [{"id": "l01", "text": "बहुत बढ़िया!", "emotion": "excited", "intensity": 3}]}
    request = runner.RunRequest(script.parse(doc), engine="chatterbox-hi", profile_id="teacher_1")
    form, files, meta = runner.build_form(request, request.script.lines[0], normalize_text)
    assert form["emotion"] == "excited" and form["emo_alpha"] == "0.6"
    assert meta["exaggeration"] == 1.0 and meta["cfg_weight"] == 0.3 and meta["watermark"] is True
    assert files == {}


def test_install_recipe_overrides_torch():
    from services import sidecar_install

    spec = sidecar_install.get_spec("chatterbox-hi")
    from urllib.parse import unquote, urlparse

    uri = spec.install_args[spec.install_args.index("--override") + 1]
    override = Path(unquote(urlparse(uri).path).lstrip("/") if sys.platform == "win32"
                    else unquote(urlparse(uri).path))
    lines = [ln for ln in override.read_text(encoding="utf-8").splitlines()
             if ln and not ln.startswith("#")]
    assert lines == ["torch==2.8.0", "torchaudio==2.8.0"]
    assert spec.torch_pins == ("torch==2.8.0", "torchaudio==2.8.0")
    assert "chatterbox-tts==0.1.7" in spec.install_args and not spec.has_source
    # perth imports pkg_resources (gone in setuptools 81) and turns the failure
    # into a None watermarker; the install must pin it and the probe catch it.
    assert "setuptools<81" in spec.install_args
    assert "PerthImplicitWatermarker is not None" in spec.probe_code


def test_sidecar_pins_every_download():
    side = _sidecar()
    for revision in (side.BASE_REVISION, side.HINDI_REVISION):
        assert len(revision) == 40 and int(revision, 16) >= 0
    source = SIDECAR.read_text(encoding="utf-8")
    calls = source.count("hf_hub_download(repo_id=")
    pinned = source.count("revision=BASE_REVISION)") + source.count("revision=HINDI_REVISION)")
    assert calls == pinned == 2 and "snapshot_download" not in source


class _FakeModel:
    def __init__(self):
        self.conds = "builtin"
        self.prepared = []
        self.watermarker = "perth"

    def prepare_conditionals(self, path, exaggeration):
        self.prepared.append(path)
        self.conds = f"voice:{path}"


def test_sidecar_reuses_a_prepared_voice_and_restores_the_builtin(tmp_path):
    side = _sidecar()
    model = _FakeModel()
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    a.write_bytes(b"one")
    b.write_bytes(b"one")  # same content, new temp file: no re-preparation
    side._conditionals(model, str(a), 0.5)
    side._conditionals(model, str(b), 0.8)
    assert model.prepared == [str(a)]
    side._conditionals(model, None, 0.5)
    assert model.conds == "builtin"


@pytest.mark.parametrize(("raw", "expected"), [(None, 0.5), ("x", 0.5), (9, 2.0), (0.1, 0.25)])
def test_sidecar_clamps_numbers(raw, expected):
    msg = {} if raw is None else {"exaggeration": raw}
    assert _sidecar()._number(msg, "exaggeration", 0.5, 0.25, 2.0) == expected


def test_requirement_file_options_survive_paths_with_spaces():
    """uv splits -c/--override values at whitespace (verified with uv 0.12.13;
    -r is fine), so a recipe must pass those files as URIs. An app installed
    under "Program Files" or a user name with a space would otherwise fail."""
    from services import sidecar_install

    for spec in sidecar_install.SPECS.values():
        args = spec.install_args
        for i, arg in enumerate(args[:-1]):
            if arg in ("-c", "--constraint", "--constraints", "--override", "--overrides"):
                value = args[i + 1]
                assert value.startswith(("file:", "{checkout_uri}")), (spec.engine_id, value)
