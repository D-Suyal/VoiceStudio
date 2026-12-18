"""Lingo commercial-only policy: non-commercial and unreviewed models are blocked.

The root conftest turns the policy off so upstream suites keep testing upstream
behaviour; every test here turns it on explicitly.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

pytestmark = pytest.mark.model_licence_gate  # real enforcement, see tests/conftest.py

NONCOMMERCIAL_REPO = "k2-fsa/OmniVoice"  # CC-BY-NC weights
UNKNOWN_REPO = "IndexTeam/IndexTTS-2.5"  # bespoke licence, unreviewed
COMMERCIAL_REPO = "openbmb/VoxCPM2"  # Apache-2.0


@pytest.fixture
def policy_on(monkeypatch):
    monkeypatch.setenv("LINGO_COMMERCIAL_ONLY", "1")


@pytest.fixture
def ma():
    return importlib.import_module("services.model_acceptance")


@pytest.fixture
def lingo_policy():
    return importlib.import_module("core.lingo_policy")


def test_env_override_wins_over_config(monkeypatch, lingo_policy):
    monkeypatch.setenv("LINGO_COMMERCIAL_ONLY", "0")
    assert lingo_policy.commercial_only() is False
    monkeypatch.setenv("LINGO_COMMERCIAL_ONLY", "1")
    assert lingo_policy.commercial_only() is True


def test_config_turns_policy_on_by_default(monkeypatch, lingo_policy):
    monkeypatch.delenv("LINGO_COMMERCIAL_ONLY", raising=False)
    assert lingo_policy.commercial_only() is True


def test_default_engine_follows_policy(monkeypatch, lingo_policy):
    monkeypatch.setenv("LINGO_COMMERCIAL_ONLY", "1")
    assert lingo_policy.default_tts_engine() == "voxcpm2"
    monkeypatch.setenv("LINGO_COMMERCIAL_ONLY", "0")
    assert lingo_policy.default_tts_engine() == "omnivoice"


@pytest.mark.parametrize("repo_id", [NONCOMMERCIAL_REPO, UNKNOWN_REPO])
def test_noncommercial_and_unknown_models_are_blocked(policy_on, ma, repo_id):
    state = ma.status(repo_id)
    assert state["blocked"] is True
    assert state["state"] == "blocked"
    assert state["accepted"] is False
    with pytest.raises(ma.ModelLicenceBlocked) as excinfo:
        ma.ensure_accepted([repo_id])
    assert excinfo.value.detail()["code"] == ma.BLOCKED_ERROR_CODE


def test_acceptance_cannot_open_a_blocked_model(policy_on, ma):
    fingerprint = ma.status(NONCOMMERCIAL_REPO)["fingerprint"]
    with pytest.raises(ma.ModelLicenceBlocked):
        ma.accept(NONCOMMERCIAL_REPO, fingerprint)
    assert ma.status(NONCOMMERCIAL_REPO)["blocked"] is True


def test_commercial_model_needs_nothing(policy_on, ma):
    state = ma.status(COMMERCIAL_REPO)
    assert state["blocked"] is False
    assert state["accepted"] is True
    ma.ensure_accepted([COMMERCIAL_REPO])  # does not raise


def test_engine_gate(policy_on, ma):
    with pytest.raises(ma.ModelLicenceBlocked):
        ma.ensure_engine_accepted("omnivoice")
    ma.ensure_engine_accepted("voxcpm2")  # does not raise
    assert ma.engine_blocked("omnivoice") is True
    assert ma.engine_blocked("voxcpm2") is False


def test_engine_without_licence_record_fails_closed(policy_on, ma):
    assert ma.engine_blocked("engine-with-no-licence-record") is True
    with pytest.raises(ma.ModelLicenceBlocked) as excinfo:
        ma.ensure_engine_accepted("engine-with-no-licence-record")
    assert excinfo.value.reason == "no_licence_record"


def test_policy_off_restores_upstream_acceptance(monkeypatch, ma):
    monkeypatch.setenv("LINGO_COMMERCIAL_ONLY", "0")
    state = ma.status(NONCOMMERCIAL_REPO)
    assert state["blocked"] is False
    assert state["required"] is True
    assert ma.engine_blocked("omnivoice") is False


def test_blocked_translation_providers(policy_on):
    engines = importlib.import_module("services.translation_engines")
    for provider in ("nllb", "google", "mymemory"):
        assert engines.get_engine(provider) is None
    assert engines.get_engine("argos") is not None


def test_default_tts_engine_is_voxcpm2(policy_on, monkeypatch):
    monkeypatch.delenv("OMNIVOICE_TTS_BACKEND", raising=False)
    prefs = importlib.import_module("core.prefs")
    monkeypatch.setattr(prefs, "get", lambda key, default=None: default)
    tts_backend = importlib.import_module("services.tts_backend")
    assert tts_backend.active_backend_id() == "voxcpm2"


# ── Test-only models: open on one computer for local comparisons ────────────

@pytest.fixture
def switch(monkeypatch, tmp_path):
    """This computer's ``allow_test_only_models`` setting, in a private lingo.db."""
    from lingo.core import db, paths, settings

    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path / "lingo")
    db.init()
    # The app's own licence-acceptance store, in memory (as test_model_acceptance does).
    store_module = importlib.import_module("services.settings_store")
    data: dict[str, str] = {}
    monkeypatch.setattr(store_module, "get_text", lambda key, default=None: data.get(key, default))
    monkeypatch.setattr(store_module, "set_text", lambda key, value: data.__setitem__(key, value))
    monkeypatch.setattr(store_module, "get_license_accepted",
                        lambda engine: data.get(f"{engine}_license_accepted") == "1")

    def turn(on: bool):
        settings.update({"allow_test_only_models": on})

    return turn


def test_only_omnivoice_is_listed_for_comparisons(lingo_policy):
    assert list(lingo_policy.test_only_models()) == [NONCOMMERCIAL_REPO]


def test_a_test_only_model_stays_blocked_until_this_computer_opens_it(policy_on, ma, switch):
    state = ma.status(NONCOMMERCIAL_REPO)
    assert state["blocked"] is True and state["test_only"] is True
    switch(True)
    state = ma.status(NONCOMMERCIAL_REPO)
    # Open, but only through the ordinary licence acceptance.
    assert state["blocked"] is False and state["required"] is True and state["state"] == "not_accepted"
    with pytest.raises(ma.ModelLicenceNotAccepted) as excinfo:
        ma.ensure_engine_accepted("omnivoice")
    assert not isinstance(excinfo.value, ma.ModelLicenceBlocked)
    ma.accept(NONCOMMERCIAL_REPO, state["fingerprint"])
    ma.ensure_engine_accepted("omnivoice")  # does not raise
    assert ma.engine_blocked("omnivoice") is False and ma.engine_test_only("omnivoice") is True
    switch(False)
    assert ma.engine_blocked("omnivoice") is True  # closing it again blocks it, acceptance or not


def test_the_switch_opens_only_the_listed_models(policy_on, ma, switch):
    switch(True)
    for repo in ("Serveurperso/OmniVoice-GGUF", UNKNOWN_REPO):
        assert ma.status(repo)["blocked"] is True and ma.status(repo)["test_only"] is False
    assert ma.engine_blocked("omnivoice-gguf") is True
    assert ma.engine_test_only("voxcpm2") is False


def test_an_unreadable_switch_keeps_test_only_models_blocked(policy_on, ma, monkeypatch):
    from lingo.core import settings

    def broken(key):
        raise OSError("lingo.db is locked")

    monkeypatch.setattr(settings, "get", broken)
    assert ma.status(NONCOMMERCIAL_REPO)["blocked"] is True


def test_lesson_script_runs_refuse_a_comparison_only_engine(policy_on, ma, switch):
    from api.routers import lingo as lingo_router
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    switch(True)
    ma.accept(NONCOMMERCIAL_REPO, ma.status(NONCOMMERCIAL_REPO)["fingerprint"])
    app = FastAPI()
    app.include_router(lingo_router.router)
    script = {"id": "scr_0001", "kind": "lesson", "language": "hi-en", "numbers": "hi", "title": "",
              "lines": [{"id": "l001", "text": "नमस्ते।", "emotion": "neutral", "intensity": 2}]}
    with TestClient(app, client=("127.0.0.1", 5000)) as client:
        res = client.post("/lingo/tts/scripts/run", json={"script": script, "engine": "omnivoice"})
    assert res.status_code == 403 and "comparisons only" in res.json()["detail"]
