"""Lingo data validation (plan Track 5): check, measure, approve, build manifests, withdraw.

Every request names the data folder (``root``, data-spec §4) on this computer.
Checks only read; approve and reject write the take's review and status;
manifests are written once and frozen; withdrawal deletes only with confirm.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter(prefix="/data")


class Root(BaseModel):
    root: str = Field(..., min_length=1, max_length=1024)


class CheckBody(Root):
    measure: bool = False
    verify_raw: bool = False


class QcBody(Root):
    take: str | None = Field(None, max_length=32)


class CoverageBody(Root):
    phase: Literal["pilot", "full"] = "pilot"


class ReviewBody(Root):
    reviewer: str = Field(..., min_length=1, max_length=64)
    notes: str = Field("", max_length=2000)


class ManifestBody(Root):
    held_out_scripts: list[str] = Field(default_factory=list, max_length=200)


class WithdrawBody(Root):
    speaker: str = Field(..., pattern=r"^spk_\d{3,}$")
    confirm: bool = False


def _folder(root: str) -> Path:
    path = Path(root)
    if not path.is_absolute() or not path.is_dir():
        raise HTTPException(status_code=422, detail=f"{root} is not a data folder on this computer.")
    return path


@router.post("/check")
async def check_data(body: CheckBody):
    from lingo.validate import check

    def run():
        data, extra = check.validate(_folder(body.root), measure=body.measure, verify_raw=body.verify_raw)
        return check.summary(data, extra)

    return await asyncio.to_thread(run)


@router.post("/qc")
async def measure_quality(body: QcBody):
    """Measure and write ``derived/qc.json`` for every take (or one)."""
    from lingo.validate import quality
    from lingo.validate.layout import open_root

    def run():
        data = open_root(_folder(body.root))
        results = {take.id: quality.write(data, take) for take in data.takes
                   if take.doc is not None and (body.take is None or take.id == body.take)}
        if body.take and not results:
            raise HTTPException(status_code=404, detail=f"No take {body.take}.")
        return {"takes": results}

    return await asyncio.to_thread(run)


@router.post("/coverage")
async def data_coverage(body: CoverageBody):
    from lingo.validate import coverage
    from lingo.validate.layout import open_root

    return await asyncio.to_thread(lambda: coverage.report(open_root(_folder(body.root)), body.phase))


@router.post("/takes/{take_id}/approve")
async def approve_take(take_id: str, body: ReviewBody):
    from lingo.validate import check

    def run():
        try:
            return check.approve(_folder(body.root), take_id, body.reviewer, body.notes)
        except check.UnknownTake as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except check.NotApprovable as exc:
            raise HTTPException(status_code=409, detail={
                "message": f"{take_id} can't be approved.",
                "problems": [{"code": p.code, "where": p.where, "message": p.message} for p in exc.problems]},
            ) from exc

    return await asyncio.to_thread(run)


@router.post("/takes/{take_id}/reject")
async def reject_take(take_id: str, body: ReviewBody):
    from lingo.validate import check

    def run():
        try:
            return check.reject(_folder(body.root), take_id, body.reviewer, body.notes)
        except check.UnknownTake as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return await asyncio.to_thread(run)


@router.post("/manifests")
async def build_manifest(body: ManifestBody):
    from lingo.validate import manifests

    def run():
        try:
            return manifests.build(_folder(body.root), held_out_scripts=tuple(body.held_out_scripts))
        except manifests.ManifestError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    return await asyncio.to_thread(run)


@router.post("/manifests/{version}/verify")
async def verify_manifest(version: str, body: Root):
    from lingo.validate import manifests

    def run():
        try:
            return manifests.verify(_folder(body.root), version)
        except manifests.ManifestError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return await asyncio.to_thread(run)


@router.post("/withdraw")
async def withdraw_speaker(body: WithdrawBody):
    """Without ``confirm`` only reports what would be removed."""
    from lingo.validate import withdrawal

    def run():
        try:
            return withdrawal.withdraw(_folder(body.root), body.speaker, confirm=body.confirm)
        except withdrawal.WithdrawalError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return await asyncio.to_thread(run)
