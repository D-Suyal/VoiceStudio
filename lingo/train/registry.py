"""Trained adapters: where they live and which one each voice uses.

    <DATA_DIR>/lingo/models/<kind>/<voice_id>/<version>/
        lora_weights.safetensors
        lora_config.json
        model_card.json

An adapter is named by its id, ``<kind>/<voice_id>/<version>`` (for example
``voxcpm2-lora/2ecdb918/v001``). Requests carry only that id; it is resolved
here to a folder inside the models directory, never taken as a path.

An adapter can only be activated when its model card records a passed quality
gate (``lingo.eval.gate.compare`` against what the voice had before), and,
where the card asks for it, a passed blind listening test
(``lingo.eval.listening``).
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from lingo.core import db, paths

#: The adapter kind each trainable engine uses.
KIND_FOR_ENGINE = {"voxcpm2": "voxcpm2-lora"}
ENGINE_FOR_KIND = {kind: engine for engine, kind in KIND_FOR_ENGINE.items()}
VOICE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
VERSION = re.compile(r"^v\d{3,}$")
WEIGHTS_FILE = "lora_weights.safetensors"
CONFIG_FILE = "lora_config.json"
CARD_FILE = "model_card.json"


class InvalidAdapter(ValueError):
    pass


class NotAllowed(RuntimeError):
    """The adapter exists but may not be activated (yet)."""


def kind_for(engine: str) -> str:
    try:
        return KIND_FOR_ENGINE[engine]
    except KeyError:
        raise InvalidAdapter(f"{engine!r} has no trainable adapters.") from None


def _check_voice(voice_id: str) -> None:
    if not VOICE_ID.fullmatch(voice_id or ""):
        raise InvalidAdapter(f"Invalid voice id {voice_id!r}.")


def voice_dir(engine: str, voice_id: str) -> Path:
    _check_voice(voice_id)
    return paths.models_dir() / kind_for(engine) / voice_id


def adapter_dir(engine: str, voice_id: str, version: str) -> Path:
    if not VERSION.fullmatch(version or ""):
        raise InvalidAdapter(f"Invalid adapter version {version!r}.")
    return voice_dir(engine, voice_id) / version


def adapter_id(engine: str, voice_id: str, version: str) -> str:
    return f"{kind_for(engine)}/{voice_id}/{version}"


def _complete(folder: Path) -> bool:
    return all((folder / name).is_file() for name in (WEIGHTS_FILE, CONFIG_FILE, CARD_FILE))


def resolve(identifier: str) -> tuple[str, Path]:
    """``(engine, folder)`` of a complete adapter; raises ``InvalidAdapter``."""
    parts = (identifier or "").split("/")
    if len(parts) != 3 or parts[0] not in ENGINE_FOR_KIND:
        raise InvalidAdapter(f"Invalid adapter id {identifier!r}; expected <kind>/<voice>/<version>.")
    engine = ENGINE_FOR_KIND[parts[0]]
    folder = adapter_dir(engine, parts[1], parts[2])
    if not _complete(folder):
        raise InvalidAdapter(f"Adapter {identifier!r} does not exist.")
    return engine, folder


def card_of(identifier: str) -> tuple[Path, dict]:
    """The folder and model card of adapter ``identifier``."""
    _, folder = resolve(identifier)
    return folder, json.loads((folder / CARD_FILE).read_text(encoding="utf-8"))


def next_version(engine: str, voice_id: str) -> str:
    existing = voice_dir(engine, voice_id)
    numbers = [
        int(p.name[1:]) for p in existing.glob("v*") if p.is_dir() and VERSION.fullmatch(p.name)
    ] if existing.is_dir() else []
    return f"v{max(numbers, default=0) + 1:03d}"


def register(engine: str, voice_id: str, source: Path, card: dict,
             extra: dict[str, Path] | None = None) -> str:
    """Copy a trained checkpoint folder in as the voice's next version.

    ``extra`` maps names inside the adapter folder to files or folders to copy
    along (the listening takes, the voice's reference measurements).
    """
    version = next_version(engine, voice_id)
    target = adapter_dir(engine, voice_id, version)
    staging = target.with_name(target.name + ".part")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    for name in (WEIGHTS_FILE, CONFIG_FILE):
        shutil.copy2(source / name, staging / name)
    for name, path in (extra or {}).items():
        if Path(path).is_dir():
            shutil.copytree(path, staging / name)
        elif Path(path).is_file():
            (staging / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, staging / name)
    card = {**card, "id": adapter_id(engine, voice_id, version), "engine": engine,
            "voice_id": voice_id, "version": version}
    (staging / CARD_FILE).write_text(json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8")
    staging.rename(target)
    return version


def active(engine: str, voice_id: str | None) -> str | None:
    """The id of the adapter ``voice_id`` uses on ``engine``, if it still exists."""
    if not voice_id or engine not in KIND_FOR_ENGINE or not VOICE_ID.fullmatch(voice_id):
        return None
    with db.connect() as conn:
        row = conn.execute(
            "SELECT version FROM active_adapters WHERE voice_id = ? AND engine = ?", (voice_id, engine)
        ).fetchone()
    if row is None or not _complete(adapter_dir(engine, voice_id, row["version"])):
        return None
    return adapter_id(engine, voice_id, row["version"])


def card(engine: str, voice_id: str, version: str) -> dict:
    folder = adapter_dir(engine, voice_id, version)
    if not _complete(folder):
        raise InvalidAdapter(f"Adapter {adapter_id(engine, voice_id, version)!r} does not exist.")
    return json.loads((folder / CARD_FILE).read_text(encoding="utf-8"))


def activation_problems(model_card: dict) -> list[str]:
    """Why an adapter may not be activated; empty when it may."""
    from lingo.eval import listening

    problems = []
    gate = model_card.get("gate")
    if not isinstance(gate, dict):
        problems.append("It was trained before quality checks existed; train it again.")
    elif not gate.get("passed"):
        reasons = "; ".join(gate.get("reasons") or []) or "it scored worse than before"
        problems.append(f"It failed the quality check against {gate.get('against', 'the voice before')}: {reasons}.")
    if (model_card.get("listening") or {}).get("required"):
        verdict = listening.verdict(model_card.get("id", ""))
        if not verdict["passed"]:
            problems.append(
                f"It needs a blind listening test first: {verdict['votes']} of {listening.MIN_VOTES} votes, "
                f"preferred in {verdict['preference_after'] or 0:.0%} (needs {listening.MIN_PREFERENCE:.0%}).")
    return problems


def activate(engine: str, voice_id: str, version: str) -> str:
    problems = activation_problems(card(engine, voice_id, version))
    if problems:
        raise NotAllowed(" ".join(problems))
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO active_adapters (voice_id, engine, version, activated_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT (voice_id, engine) DO UPDATE SET version = excluded.version, "
            "activated_at = excluded.activated_at",
            (voice_id, engine, version, db.now()),
        )
    return adapter_id(engine, voice_id, version)


def deactivate(engine: str, voice_id: str) -> bool:
    _check_voice(voice_id)
    with db.connect() as conn:
        cur = conn.execute(
            "DELETE FROM active_adapters WHERE voice_id = ? AND engine = ?", (voice_id, engine)
        )
    return cur.rowcount > 0


def listing(engine: str | None = None, voice_id: str | None = None) -> list[dict]:
    """Every complete adapter's model card, with ``active`` marked."""
    found = []
    for eng, kind in sorted(KIND_FOR_ENGINE.items()):
        if engine and eng != engine:
            continue
        root = paths.models_dir() / kind
        if not root.is_dir():
            continue
        for voice in sorted(p for p in root.iterdir() if p.is_dir()):
            if voice_id and voice.name != voice_id:
                continue
            current = active(eng, voice.name)
            for folder in sorted(p for p in voice.iterdir() if p.is_dir() and VERSION.fullmatch(p.name)):
                if not _complete(folder):
                    continue
                try:
                    card = json.loads((folder / CARD_FILE).read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                card["active"] = card.get("id") == current
                card["activation_problems"] = activation_problems(card)
                found.append(card)
    return found


def delete(engine: str, voice_id: str, version: str) -> None:
    folder = adapter_dir(engine, voice_id, version)
    if not folder.is_dir():
        raise InvalidAdapter(f"Adapter {adapter_id(engine, voice_id, version)!r} does not exist.")
    identifier = adapter_id(engine, voice_id, version)
    if active(engine, voice_id) == identifier:
        deactivate(engine, voice_id)
    # A later adapter can get the same version number; it must not inherit these votes.
    with db.connect() as conn:
        conn.execute("DELETE FROM listening_votes WHERE adapter_id = ?", (identifier,))
        conn.execute("DELETE FROM listening_sessions WHERE adapter_id = ?", (identifier,))
    shutil.rmtree(folder)
