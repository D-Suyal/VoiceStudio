"""Where Lingo keeps its packaged assets and its runtime data.

Packaged assets (taxonomies, schemas) live inside the ``lingo`` package.
Runtime data lives under VoiceStudio's data directory in ``lingo/`` so it is
backed up, relocated and reset together with the rest of the app's data.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parents[1]
TAXONOMY_DIR = PACKAGE_DIR / "taxonomies"
SCHEMA_DIR = PACKAGE_DIR / "schemas"


def _app_data_dir() -> Path:
    """VoiceStudio's data directory, resolved the same way the backend does."""
    config = sys.modules.get("core.config")
    if config is not None and getattr(config, "DATA_DIR", None):
        return Path(config.DATA_DIR)
    override = os.environ.get("OMNIVOICE_DATA_DIR")
    if override:
        return Path(override)
    try:
        from core.config import get_app_data_dir  # backend on sys.path

        return Path(get_app_data_dir())
    except ImportError:
        return Path.home() / ".omnivoice"


def data_dir() -> Path:
    """Root of Lingo's runtime data: ``<DATA_DIR>/lingo``."""
    return _app_data_dir() / "lingo"


def outputs_dir() -> Path:
    return data_dir() / "outputs"


def models_dir() -> Path:
    return data_dir() / "models"


def db_path() -> Path:
    return data_dir() / "lingo.db"
