"""Blind A/B listening: does the trained voice sound better to people?

No speech-emotion model cleared for commercial use handles Hindi, so the
emotion check is human. Each adapter keeps its evaluation takes next to the
takes of what it replaces (``listening/before`` and ``listening/after``). A
listening session shuffles which side is "a" for every pair, so listeners
cannot tell which is new; votes are stored per session and pair.

``verdict`` counts the votes. GRPO adapters need a passing verdict before
they can be activated (``lingo.train.registry.activate``): their reward
cannot hear emotion, which is how GRPO flattens expressive speech.
"""

from __future__ import annotations

import random
import secrets
from pathlib import Path

from lingo.core import db

FOLDER = "listening"
SIDES = ("before", "after")
#: Votes needed before a verdict counts, and the share "after" must win.
MIN_VOTES = 16
MIN_PREFERENCE = 0.5


class InvalidVote(ValueError):
    pass


def pairs(adapter_folder: Path) -> list[str]:
    root = adapter_folder / FOLDER
    before = {p.stem for p in (root / "before").glob("*.wav")}
    after = {p.stem for p in (root / "after").glob("*.wav")}
    return sorted(before & after)


def audio(adapter_folder: Path, session_id: str, pair_id: str, slot: str) -> Path:
    """The file behind slot ``a`` or ``b`` of a pair in a session."""
    if slot not in ("a", "b"):
        raise InvalidVote("Slot must be 'a' or 'b'.")
    with db.connect() as conn:
        row = conn.execute("SELECT a_side FROM listening_sessions WHERE session_id = ? AND pair_id = ?",
                           (session_id, pair_id)).fetchone()
    if row is None:
        raise InvalidVote("Unknown listening session or pair.")
    side = row["a_side"] if slot == "a" else _other(row["a_side"])
    path = adapter_folder / FOLDER / side / f"{pair_id}.wav"
    if not path.is_file():
        raise InvalidVote("This pair's audio is missing.")
    return path


def _other(side: str) -> str:
    return "after" if side == "before" else "before"


def start(adapter_id: str, adapter_folder: Path) -> dict:
    """A new session: every pair with a shuffled side order."""
    found = pairs(adapter_folder)
    if not found:
        raise InvalidVote("This adapter has no listening pairs.")
    session_id = secrets.token_hex(8)
    rng = random.Random(secrets.randbits(64))
    order = list(found)
    rng.shuffle(order)
    with db.connect() as conn:
        conn.executemany(
            "INSERT INTO listening_sessions (session_id, adapter_id, pair_id, a_side, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            [(session_id, adapter_id, pair, rng.choice(SIDES), db.now()) for pair in order])
    return {"session_id": session_id, "pairs": order}


def vote(adapter_id: str, session_id: str, pair_id: str, choice: str) -> None:
    """``choice``: ``a``, ``b`` or ``same``; one vote per pair per session."""
    if choice not in ("a", "b", "same"):
        raise InvalidVote("Choice must be 'a', 'b' or 'same'.")
    with db.connect() as conn:
        row = conn.execute(
            "SELECT a_side FROM listening_sessions WHERE session_id = ? AND pair_id = ? AND adapter_id = ?",
            (session_id, pair_id, adapter_id)).fetchone()
        if row is None:
            raise InvalidVote("Unknown listening session or pair.")
        side = "same" if choice == "same" else (row["a_side"] if choice == "a" else _other(row["a_side"]))
        conn.execute(
            "INSERT INTO listening_votes (adapter_id, session_id, pair_id, choice, created_at) "
            "VALUES (?, ?, ?, ?, ?) ON CONFLICT (session_id, pair_id) DO UPDATE SET "
            "choice = excluded.choice, created_at = excluded.created_at",
            (adapter_id, session_id, pair_id, side, db.now()))


def verdict(adapter_id: str) -> dict:
    with db.connect() as conn:
        rows = conn.execute("SELECT choice, COUNT(*) AS n FROM listening_votes WHERE adapter_id = ? "
                            "GROUP BY choice", (adapter_id,)).fetchall()
    counts = {"before": 0, "after": 0, "same": 0}
    for row in rows:
        counts[row["choice"]] = row["n"]
    total = sum(counts.values())
    preference = (counts["after"] + 0.5 * counts["same"]) / total if total else None
    return {
        **counts, "votes": total,
        "preference_after": round(preference, 3) if preference is not None else None,
        "enough_votes": total >= MIN_VOTES,
        "passed": total >= MIN_VOTES and preference is not None and preference >= MIN_PREFERENCE,
    }
