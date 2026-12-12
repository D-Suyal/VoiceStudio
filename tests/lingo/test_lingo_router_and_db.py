"""Lingo's package router, its own job queue, and lingo.db migrations."""

from __future__ import annotations

import json
import sqlite3

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.routers import lingo as lingo_router
from api.routers.lingo import _jobs
from core import db as core_db
from lingo.core import db as lingo_db
from lingo.core import paths


@pytest.fixture
def lingo_data(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path / "lingo")
    job_db = str(tmp_path / "omnivoice.db")
    monkeypatch.setattr(core_db, "DB_PATH", job_db)
    with sqlite3.connect(job_db) as conn:
        conn.executescript(core_db._BASE_SCHEMA)
    return tmp_path


def _app() -> FastAPI:
    app = FastAPI()
    app.include_router(lingo_router.router)
    return app


def _frames(body: str) -> list[dict]:
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]


def test_status_reports_policy_taxonomies_and_creates_the_database(lingo_data):
    with TestClient(_app(), client=("127.0.0.1", 5000)) as client:
        res = client.get("/lingo/status")
    assert res.status_code == 200
    body = res.json()
    assert body["db_schema_version"] == lingo_db.SCHEMA_VERSION
    assert len(body["emotions"]) == 8
    assert "arkit52.v1" in body["taxonomies"]
    assert "face" in body["schemas"]
    assert (lingo_data / "lingo" / "lingo.db").is_file()


def test_routes_are_admin_only_off_loopback(lingo_data):
    remote = TestClient(_app(), client=("192.168.1.20", 5000))
    assert remote.get("/lingo/status").status_code == 403
    assert remote.post("/lingo/tasks/cancel/lingo-x").status_code == 403


def test_a_job_runs_on_the_lingo_queue_and_streams_to_done(lingo_data):
    async def job():
        yield f"data: {json.dumps({'type': 'progress', 'pct': 50})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    with TestClient(_app(), client=("127.0.0.1", 5000)) as client:
        task_id = client.portal.call(_jobs.submit, "selftest", job)
        body = client.get(f"/lingo/tasks/stream/{task_id}").text

    assert [f["type"] for f in _frames(body)] == ["progress", "done"]
    from core import job_store

    row = job_store.get(task_id)
    assert row["type"] == "lingo.selftest"
    assert row["status"] == "done"


def test_unknown_and_foreign_tasks_are_not_found(lingo_data):
    from core import job_store

    job_store.create("dub-123", type="dub")
    with TestClient(_app(), client=("127.0.0.1", 5000)) as client:
        assert client.get("/lingo/tasks/stream/nope").status_code == 404
        assert client.get("/lingo/tasks/stream/dub-123").status_code == 404
        assert client.post("/lingo/tasks/cancel/nope").status_code == 404


def test_database_migrates_once_and_refuses_a_newer_schema(tmp_path):
    target = tmp_path / "lingo.db"
    lingo_db.init(target)
    lingo_db._ready.discard(target)
    lingo_db.init(target)  # idempotent on an up-to-date file
    with sqlite3.connect(target) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == lingo_db.SCHEMA_VERSION
        conn.execute("SELECT voice_id, emotion, audio_path FROM emotion_refs").fetchall()
        conn.execute(f"PRAGMA user_version = {lingo_db.SCHEMA_VERSION + 1}")
    lingo_db._ready.discard(target)
    with pytest.raises(RuntimeError, match="newer"):
        lingo_db.init(target)
