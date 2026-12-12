"""JSON Schema checks for every Lingo data file (data-spec §6).

Schema checks only verify the shape of one file. Cross-file checks (IDs exist,
labels are in the taxonomy, times fit the audio) belong to ``lingo.validate``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

from lingo.core.paths import SCHEMA_DIR

# File name in a take folder -> schema that checks it.
SCHEMA_FOR_FILE = {
    "script.json": "script",
    "speaker.json": "speaker",
    "session.json": "session",
    "take.json": "take",
    "transcript.json": "transcript",
    "emotion.json": "emotion",
    "face.json": "face",
    "gestures.json": "gestures",
    "qc.json": "qc",
    "review.json": "review",
    "index.json": "library-index",
}


@dataclass(frozen=True)
class SchemaProblem:
    path: str  # JSON pointer-ish location inside the file, "" for the root
    message: str

    def __str__(self) -> str:
        return f"{self.path or '(root)'}: {self.message}"


class UnknownSchema(LookupError):
    pass


def available() -> list[str]:
    return sorted(p.name.removesuffix(".schema.json") for p in SCHEMA_DIR.glob("*.schema.json"))


@lru_cache(maxsize=None)
def load(name: str) -> dict:
    path = SCHEMA_DIR / f"{name}.schema.json"
    if not path.is_file():
        raise UnknownSchema(f"Unknown schema: {name}")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


@lru_cache(maxsize=None)
def _validator(name: str):
    from jsonschema import Draft202012Validator, FormatChecker

    schema = load(name)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, format_checker=FormatChecker())


def validate(name: str, document: object) -> list[SchemaProblem]:
    """All schema problems in ``document``; an empty list means it is valid."""
    errors = sorted(_validator(name).iter_errors(document), key=lambda e: list(e.absolute_path))
    return [
        SchemaProblem("/".join(str(p) for p in error.absolute_path), error.message)
        for error in errors
    ]


def schema_for_file(file_name: str) -> str | None:
    return SCHEMA_FOR_FILE.get(file_name)
