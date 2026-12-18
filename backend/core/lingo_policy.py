"""Lingo fork policy: only models licensed for commercial use may run.

The fork generates audio for a revenue-generating app, so a model whose
declared licence category is anything other than ``commercial`` (see
``services.model_licenses.license_category``) is blocked outright, not merely
gated behind an acceptance dialog. Settings come from ``config/lingo.json``;
``LINGO_COMMERCIAL_ONLY`` overrides ``commercialOnly`` (the test suite turns it
off so upstream behaviour stays testable). A missing or unreadable config fails
closed: the policy stays on.

**Test-only models.** ``testOnlyModels`` names non-commercial models that may
be opened on one computer for local comparisons (never for audio that ships),
each with why. They stay blocked until that computer turns on the Lingo
setting ``allow_test_only_models``; then they need the ordinary licence
acceptance instead, and lesson script runs still refuse them.
"""

from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)

_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "lingo.json"
_DEFAULTS = {
    "commercialOnly": True,
    "defaultTtsEngine": "voxcpm2",
    "blockedTranslationProviders": ["nllb", "google", "mymemory"],
    "testOnlyModels": {},
    "settings": {"chatterbox_watermark": True, "allow_test_only_models": False},
}
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}
UPSTREAM_DEFAULT_TTS_ENGINE = "omnivoice"


@lru_cache(maxsize=1)
def _config() -> dict:
    try:
        with _CONFIG_PATH.open(encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, ValueError):
        logger.warning("config/lingo.json unreadable; commercial-only policy stays on", exc_info=True)
        return dict(_DEFAULTS)
    if not isinstance(value, dict):
        logger.warning("config/lingo.json is not an object; commercial-only policy stays on")
        return dict(_DEFAULTS)
    return {**_DEFAULTS, **value}


def commercial_only() -> bool:
    """Whether non-commercial and unreviewed models are blocked."""
    override = os.environ.get("LINGO_COMMERCIAL_ONLY", "").strip().lower()
    if override in _TRUE:
        return True
    if override in _FALSE:
        return False
    return _config().get("commercialOnly") is not False


def default_tts_engine() -> str:
    """Fallback TTS engine when neither env nor prefs choose one."""
    if not commercial_only():
        return UPSTREAM_DEFAULT_TTS_ENGINE
    engine = _config().get("defaultTtsEngine")
    return engine if isinstance(engine, str) and engine.strip() else _DEFAULTS["defaultTtsEngine"]


def blocked_translation_providers() -> frozenset[str]:
    """Translation providers this build refuses (non-commercial or unlicensed)."""
    if not commercial_only():
        return frozenset()
    value = _config().get("blockedTranslationProviders")
    if not isinstance(value, list):
        value = _DEFAULTS["blockedTranslationProviders"]
    return frozenset(str(v).strip().lower() for v in value if str(v).strip())


def test_only_models() -> dict[str, str]:
    """Non-commercial models this build lets a computer open for local comparisons: repo -> why."""
    value = _config().get("testOnlyModels")
    if not isinstance(value, dict):
        return {}
    return {str(k): str(v) for k, v in value.items() if isinstance(k, str) and k.strip()}


def test_only_switched_on() -> bool:
    """Whether this computer opened its test-only models (Lingo setting; anything unreadable: no)."""
    try:
        from lingo.core import settings

        return settings.get("allow_test_only_models") is True
    except Exception:  # noqa: BLE001 — an unreadable setting must not open the gate
        logger.warning("Lingo setting allow_test_only_models unreadable; test-only models stay blocked",
                       exc_info=True)
        return False


def test_only_allowed(repo_id: str) -> bool:
    """Whether the commercial-only policy lets ``repo_id`` run here, for comparisons only."""
    return repo_id in test_only_models() and test_only_switched_on()


def setting_defaults() -> dict:
    """Defaults of the user-changeable Lingo settings (``lingo.core.settings``)."""
    value = _config().get("settings")
    return {**_DEFAULTS["settings"], **(value if isinstance(value, dict) else {})}
