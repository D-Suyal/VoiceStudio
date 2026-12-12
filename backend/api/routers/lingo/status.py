"""What the Lingo screens need to know before they draw anything."""

from __future__ import annotations

from core import lingo_policy
from fastapi import APIRouter
from starlette.concurrency import run_in_threadpool

from . import _jobs

router = APIRouter()


def _status() -> dict:
    import lingo
    from lingo.core import db, paths, schemas, taxonomy

    db.init()
    return {
        "version": lingo.__version__,
        "commercial_only": lingo_policy.commercial_only(),
        "default_tts_engine": lingo_policy.default_tts_engine(),
        "data_dir": str(paths.data_dir()),
        "db_schema_version": db.SCHEMA_VERSION,
        "taxonomies": taxonomy.available(),
        "schemas": schemas.available(),
        "emotions": taxonomy.emotion_ids(),
        "active_jobs": _jobs.active_count(),
    }


@router.get("/status")
async def status():
    # Creating lingo.db touches the disk; keep it off the event loop.
    return await run_in_threadpool(_status)
