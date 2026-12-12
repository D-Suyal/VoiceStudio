"""Lingo's own SQLite database, ``<DATA_DIR>/lingo/lingo.db``.

Kept apart from VoiceStudio's database on purpose: a fork-only Alembic
revision would collide with upstream's next one. Migrations here are an
ordered list applied by ``PRAGMA user_version``; append, never edit, so an
existing database always upgrades in place.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from lingo.core import paths

# Each entry upgrades the schema by one version. Append only.
_MIGRATIONS: tuple[str, ...] = (
    # v1: one reference clip per (voice, emotion). Engines without a native
    # emotion control (IndicF5, MOSS-TTS) are steered by the reference clip.
    """
    CREATE TABLE emotion_refs (
        voice_id    TEXT NOT NULL,
        emotion     TEXT NOT NULL,
        audio_path  TEXT NOT NULL,
        transcript  TEXT NOT NULL DEFAULT '',
        created_at  REAL NOT NULL,
        PRIMARY KEY (voice_id, emotion)
    );
    """,
    # v2: Lingo settings (JSON values); defaults live in config/lingo.json.
    """
    CREATE TABLE settings (
        key         TEXT PRIMARY KEY,
        value       TEXT NOT NULL,
        updated_at  REAL NOT NULL
    );
    """,
    # v3: the trained adapter (lingo/train) each voice uses on an engine.
    # The adapters themselves live on disk under <DATA_DIR>/lingo/models.
    """
    CREATE TABLE active_adapters (
        voice_id     TEXT NOT NULL,
        engine       TEXT NOT NULL,
        version      TEXT NOT NULL,
        activated_at REAL NOT NULL,
        PRIMARY KEY (voice_id, engine)
    );
    """,
    # v4: blind A/B listening between an adapter and what it replaces
    # (lingo/eval/listening.py). A session fixes which side is "a" per pair.
    """
    CREATE TABLE listening_sessions (
        session_id  TEXT NOT NULL,
        adapter_id  TEXT NOT NULL,
        pair_id     TEXT NOT NULL,
        a_side      TEXT NOT NULL CHECK (a_side IN ('before', 'after')),
        created_at  REAL NOT NULL,
        PRIMARY KEY (session_id, pair_id)
    );
    CREATE TABLE listening_votes (
        adapter_id  TEXT NOT NULL,
        session_id  TEXT NOT NULL,
        pair_id     TEXT NOT NULL,
        choice      TEXT NOT NULL CHECK (choice IN ('before', 'after', 'same')),
        created_at  REAL NOT NULL,
        PRIMARY KEY (session_id, pair_id)
    );
    CREATE INDEX listening_votes_adapter ON listening_votes (adapter_id);
    """,
    # v5: Devanagari spellings of English words the team corrected or
    # confirmed (lingo/tts/hinglish.py); they take precedence over the
    # bundled word list.
    """
    CREATE TABLE hinglish_words (
        word        TEXT PRIMARY KEY,
        spelling    TEXT NOT NULL,
        reviewed    INTEGER NOT NULL CHECK (reviewed IN (0, 1)),
        updated_at  REAL NOT NULL
    );
    """,
)

SCHEMA_VERSION = len(_MIGRATIONS)

_lock = threading.Lock()
_ready: set[Path] = set()


def _migrate(conn: sqlite3.Connection) -> None:
    current = conn.execute("PRAGMA user_version").fetchone()[0]
    if current > SCHEMA_VERSION:
        raise RuntimeError(
            f"lingo.db schema v{current} is newer than this app understands (v{SCHEMA_VERSION}); "
            "update the app before opening this data directory."
        )
    for version in range(current, SCHEMA_VERSION):
        with conn:
            conn.executescript(_MIGRATIONS[version])
            conn.execute(f"PRAGMA user_version = {version + 1}")


def init(path: Path | None = None) -> Path:
    """Create or upgrade the database; safe to call repeatedly."""
    target = path or paths.db_path()
    with _lock:
        if target in _ready:
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(target)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            _migrate(conn)
        finally:
            conn.close()
        _ready.add(target)
    return target


@contextmanager
def connect(path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """A connection to an initialised database; commits on success."""
    target = init(path)
    conn = sqlite3.connect(target, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def now() -> float:
    return time.time()
