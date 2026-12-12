"""Lingo settings: read all, change some."""

from __future__ import annotations

from fastapi import APIRouter, Body, HTTPException
from starlette.concurrency import run_in_threadpool

router = APIRouter(prefix="/settings")


@router.get("")
async def get_settings():
    from lingo.core import settings

    return {"settings": await run_in_threadpool(settings.describe)}


@router.put("")
async def put_settings(changes: dict = Body(...)):
    from lingo.core import settings

    try:
        await run_in_threadpool(settings.update, changes)
    except settings.InvalidSetting as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"settings": await run_in_threadpool(settings.describe)}
