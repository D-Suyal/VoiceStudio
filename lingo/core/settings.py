"""User-changeable Lingo settings, stored in lingo.db.

Each setting has a type and a default from ``config/lingo.json``
(``settings``); a stored value overrides the default. Unknown keys and values
of the wrong type are refused rather than stored.
"""

from __future__ import annotations

import json

from lingo.core import db

#: key -> (type, description)
KNOWN: dict[str, tuple[type, str]] = {
    "chatterbox_watermark": (
        bool,
        "Embed Resemble AI's inaudible Perth watermark in Chatterbox output.",
    ),
    "allow_test_only_models": (
        bool,
        "Let this computer run the non-commercial models listed in config/lingo.json "
        "(testOnlyModels) for local comparisons, after accepting their licence. "
        "Their audio must never ship; lesson script runs still refuse them.",
    ),
}


class InvalidSetting(ValueError):
    pass


def _defaults() -> dict:
    from core import lingo_policy

    return {key: lingo_policy.setting_defaults().get(key) for key in KNOWN}


def _check(key: str, value: object) -> None:
    if key not in KNOWN:
        raise InvalidSetting(f"Unknown setting {key!r}.")
    kind = KNOWN[key][0]
    # bool is a subclass of int; never accept one for the other.
    if type(value) is not kind:
        raise InvalidSetting(f"{key} must be a {kind.__name__}.")


def all_settings() -> dict:
    values = _defaults()
    with db.connect() as conn:
        for row in conn.execute("SELECT key, value FROM settings"):
            if row["key"] in KNOWN:
                values[row["key"]] = json.loads(row["value"])
    return values


def get(key: str):
    if key not in KNOWN:
        raise InvalidSetting(f"Unknown setting {key!r}.")
    return all_settings()[key]


def update(changes: dict) -> dict:
    """Apply every change or none; returns the full settings."""
    for key, value in changes.items():
        _check(key, value)
    with db.connect() as conn:
        for key, value in changes.items():
            conn.execute(
                "INSERT INTO settings (key, value, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
                (key, json.dumps(value), db.now()),
            )
    return all_settings()


def describe() -> list[dict]:
    values = all_settings()
    defaults = _defaults()
    return [
        {"key": key, "type": kind.__name__, "description": text,
         "value": values[key], "default": defaults[key]}
        for key, (kind, text) in KNOWN.items()
    ]
