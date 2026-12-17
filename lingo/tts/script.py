"""Loading and checking a generation script (``script.json``).

The schema checks the shape; this adds what a schema cannot: emotion labels
must exist in the taxonomy and line ids must be unique.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from lingo.core import schemas, taxonomy
from lingo.core.schemas import SchemaProblem

NUMBERS_DEFAULT = "hi"


@dataclass(frozen=True)
class Line:
    id: str
    text: str
    emotion: str
    intensity: int
    seed: int
    voice: str | None = None
    gesture_cue: str | None = None
    #: Silence after the line in the joined passage (lingo.tts.assemble); None: not joined.
    pause_after_ms: int | None = None


@dataclass(frozen=True)
class Script:
    id: str
    kind: str
    numbers: str
    lines: tuple[Line, ...]
    title: str = ""


def problems(document: object) -> list[SchemaProblem]:
    """Every reason ``document`` cannot be run; empty when it can."""
    found = schemas.validate("script", document)
    if found or not isinstance(document, dict):
        return found
    known = set(taxonomy.emotion_ids())
    seen: set[str] = set()
    for index, line in enumerate(document["lines"]):
        where = f"lines/{index}"
        if line["emotion"] not in known:
            found.append(SchemaProblem(f"{where}/emotion", f"unknown emotion {line['emotion']!r}"))
        if line["id"] in seen:
            found.append(SchemaProblem(f"{where}/id", f"duplicate line id {line['id']!r}"))
        seen.add(line["id"])
        if not line["text"].strip():
            found.append(SchemaProblem(f"{where}/text", "text is blank"))
    return found


def default_seed(script_id: str, line_id: str) -> int:
    """Stable per line, so an unchanged script regenerates the same take."""
    digest = hashlib.sha256(f"{script_id}/{line_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFF_FFFF


def parse(document: dict) -> Script:
    """A checked script; raises ``ValueError`` listing every problem."""
    found = problems(document)
    if found:
        raise ValueError("; ".join(str(p) for p in found))
    lines = tuple(
        Line(
            id=line["id"],
            text=line["text"].strip(),
            emotion=line["emotion"],
            intensity=line["intensity"],
            seed=line.get("seed", default_seed(document["id"], line["id"])),
            voice=line.get("voice"),
            gesture_cue=line.get("gesture_cue"),
            pause_after_ms=line.get("pause_after_ms"),
        )
        for line in document["lines"]
    )
    return Script(
        id=document["id"],
        kind=document["kind"],
        numbers=document.get("numbers", NUMBERS_DEFAULT),
        lines=lines,
        title=document.get("title", ""),
    )
