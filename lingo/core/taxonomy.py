"""Versioned vocabularies shared by data, generation and training.

Every label file names the taxonomy version it uses (``emotions.v1``), so a
new version never invalidates data labelled with an older one.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache

from lingo.core.paths import TAXONOMY_DIR

_NAME = re.compile(r"^(?P<kind>[a-z0-9_]+)\.v(?P<version>\d+)$")


class UnknownTaxonomy(LookupError):
    pass


@lru_cache(maxsize=None)
def load(name: str) -> dict:
    """Load a taxonomy by versioned name, e.g. ``emotions.v1``."""
    if not _NAME.match(name):
        raise UnknownTaxonomy(f"Not a versioned taxonomy name: {name!r}")
    path = TAXONOMY_DIR / f"{name}.json"
    if not path.is_file():
        raise UnknownTaxonomy(f"Unknown taxonomy: {name}")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def available() -> list[str]:
    return sorted(p.stem for p in TAXONOMY_DIR.glob("*.v*.json"))


def latest(kind: str) -> str:
    """Newest version of a taxonomy kind, e.g. ``latest("emotions") == "emotions.v1"``."""
    versions = [
        int(m.group("version"))
        for name in available()
        if (m := _NAME.match(name)) and m.group("kind") == kind
    ]
    if not versions:
        raise UnknownTaxonomy(f"No taxonomy of kind {kind!r}")
    return f"{kind}.v{max(versions)}"


def emotion_ids(name: str = "emotions.v1") -> list[str]:
    return [e["id"] for e in load(name)["emotions"]]


def gesture_ids(name: str = "gestures.v1") -> list[str]:
    return [g["id"] for g in load(name)["gestures"]]


def face_channels(name: str = "arkit52.v1") -> list[str]:
    """The 59 face.json channels in order: 52 blendshapes, then 7 angles."""
    data = load(name)
    return [*data["blendshapes"], *data["angles"]]


def skeleton_bones(name: str = "skeleton.v1") -> list[str]:
    return [b["name"] for b in load(name)["bones"]]
