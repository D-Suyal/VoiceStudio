"""Voice training: check a dataset, train and improve adapters, test and choose them."""

from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import _jobs

router = APIRouter()

_RUN_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")
_SESSION = re.compile(r"^[0-9a-f]{16}$")
_PAIR = re.compile(r"^l\d{2,}$")


class DatasetBody(BaseModel):
    dataset_dir: str = Field(..., min_length=1, max_length=1024)


class TrainBody(DatasetBody):
    voice_id: str = Field(..., min_length=1, max_length=64)
    steps: int | None = Field(None, ge=10, le=3000)
    # Lowers the noise limit for this run, to test the pipeline on home recordings.
    min_dnsmos: float | None = Field(None, ge=2.0, le=5.0)


class GrpoBody(BaseModel):
    voice_id: str = Field(..., min_length=1, max_length=64)
    version: str = Field(..., min_length=1, max_length=16)
    steps: int | None = Field(None, ge=5, le=1000)


class ActivateBody(BaseModel):
    version: str = Field(..., min_length=1, max_length=16)


class VoteBody(BaseModel):
    pair_id: str = Field(..., min_length=1, max_length=16)
    choice: str = Field(..., pattern="^(a|b|same)$")


def _engine_or_404(engine: str) -> None:
    from lingo.train import registry

    if engine not in registry.KIND_FOR_ENGINE:
        raise HTTPException(status_code=404, detail=f"{engine!r} can't be trained.")


def _ready_to_train() -> None:
    """409 unless the trainer, the base model, the quality checks and the GPU are free."""
    from lingo.eval import scorers
    from lingo.train import gpu, voxcpm_lora

    try:
        voxcpm_lora.trainer_python()
        voxcpm_lora.pretrained_path()
    except voxcpm_lora.TrainingUnavailable as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not scorers.status()["ready"]:
        raise HTTPException(status_code=409, detail="Lingo's quality checks aren't installed. "
                                                    "Install them (POST /lingo/eval/install), then train.")
    if gpu.holder():
        raise HTTPException(status_code=409, detail=f"The GPU is busy: {gpu.holder()}.")


async def _submit(kind: str, events, meta: dict) -> str:
    async def job():
        async for event in events:
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

    return await _jobs.submit(kind, job, meta=meta)


@router.post("/train/{engine}/check")
async def check_dataset(engine: str, body: DatasetBody):
    _engine_or_404(engine)
    from lingo.train import dataset

    return dataset.check(Path(body.dataset_dir)).as_dict()


@router.post("/train/{engine}")
async def train(engine: str, body: TrainBody):
    _engine_or_404(engine)
    from lingo.train import dataset, registry, voxcpm_lora
    from services.model_lifecycle import unload_all
    from services.text_normalization import normalize_text

    if not registry.VOICE_ID.fullmatch(body.voice_id):
        raise HTTPException(status_code=400, detail="Invalid voice id.")
    report = dataset.check(Path(body.dataset_dir))
    if not report.ok:
        raise HTTPException(status_code=422, detail=report.as_dict())
    _ready_to_train()
    request = voxcpm_lora.TrainRequest(Path(body.dataset_dir), body.voice_id, body.steps, body.min_dnsmos)
    task_id = await _submit(f"train_{engine}", voxcpm_lora.run(request, normalize_text, unload_all),
                            {"voice_id": body.voice_id, "engine": engine, "minutes": round(report.minutes, 2)})
    return {"task_id": task_id, "engine": engine, "voice_id": body.voice_id, "dataset": report.as_dict()}


@router.post("/train/{engine}/runs/{run_id}/resume")
async def resume_training(engine: str, run_id: str):
    _engine_or_404(engine)
    if not _RUN_ID.fullmatch(run_id):
        raise HTTPException(status_code=400, detail="Invalid run id.")
    from lingo.train import voxcpm_lora
    from services.model_lifecycle import unload_all
    from services.text_normalization import normalize_text

    try:
        voxcpm_lora.run_dir_for(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    _ready_to_train()
    task_id = await _submit(f"train_{engine}", voxcpm_lora.resume(run_id, normalize_text, unload_all),
                            {"run_id": run_id, "engine": engine, "resumed": True})
    return {"task_id": task_id, "run_id": run_id}


@router.post("/train/{engine}/grpo")
async def train_grpo(engine: str, body: GrpoBody):
    _engine_or_404(engine)
    from lingo.train import registry, voxcpm_grpo
    from services.model_lifecycle import unload_all
    from services.text_normalization import normalize_text

    try:
        start = registry.card(engine, body.voice_id, body.version)
    except registry.InvalidAdapter as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if not (start.get("gate") or {}).get("passed"):
        raise HTTPException(status_code=409, detail="GRPO starts from an adapter that passed its quality check.")
    _ready_to_train()
    request = voxcpm_grpo.GrpoRequest(body.voice_id, body.version, body.steps)
    task_id = await _submit(f"grpo_{engine}", voxcpm_grpo.run(request, normalize_text, unload_all),
                            {"voice_id": body.voice_id, "engine": engine, "from": start.get("id")})
    return {"task_id": task_id, "engine": engine, "voice_id": body.voice_id, "from": start.get("id")}


@router.get("/adapters")
async def list_adapters(engine: str | None = None, voice_id: str | None = None):
    from lingo.train import registry

    return {"adapters": registry.listing(engine, voice_id)}


@router.put("/adapters/{engine}/{voice_id}/active")
async def activate_adapter(engine: str, voice_id: str, body: ActivateBody):
    _engine_or_404(engine)
    from lingo.train import registry

    try:
        return {"active": registry.activate(engine, voice_id, body.version)}
    except registry.InvalidAdapter as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except registry.NotAllowed as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.delete("/adapters/{engine}/{voice_id}/active")
async def deactivate_adapter(engine: str, voice_id: str):
    _engine_or_404(engine)
    from lingo.train import registry

    try:
        if not registry.deactivate(engine, voice_id):
            raise HTTPException(status_code=404, detail="This voice has no active adapter.")
    except registry.InvalidAdapter as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"active": None}


@router.delete("/adapters/{engine}/{voice_id}/{version}")
async def delete_adapter(engine: str, voice_id: str, version: str):
    _engine_or_404(engine)
    from lingo.train import registry

    try:
        registry.delete(engine, voice_id, version)
    except registry.InvalidAdapter as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"deleted": True}


# ---- blind A/B listening ----------------------------------------------------


def _adapter(engine: str, voice_id: str, version: str) -> tuple[str, Path]:
    _engine_or_404(engine)
    from lingo.train import registry

    try:
        registry.card(engine, voice_id, version)
    except registry.InvalidAdapter as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return registry.adapter_id(engine, voice_id, version), registry.adapter_dir(engine, voice_id, version)


@router.post("/adapters/{engine}/{voice_id}/{version}/listening")
async def start_listening(engine: str, voice_id: str, version: str):
    """A new blind session: pairs of the same line, old and new voice in random order."""
    from lingo.eval import listening

    adapter_id, folder = _adapter(engine, voice_id, version)
    try:
        session = listening.start(adapter_id, folder)
    except listening.InvalidVote as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    base = f"/lingo/adapters/{engine}/{voice_id}/{version}/listening/{session['session_id']}"
    return {**session, "pairs": [{"pair_id": p, "a": f"{base}/{p}/a", "b": f"{base}/{p}/b"}
                                 for p in session["pairs"]],
            "vote": f"{base}/votes"}


@router.get("/adapters/{engine}/{voice_id}/{version}/listening/{session_id}/{pair_id}/{slot}")
async def listening_audio(engine: str, voice_id: str, version: str, session_id: str, pair_id: str, slot: str):
    from lingo.eval import listening

    if not (_SESSION.fullmatch(session_id) and _PAIR.fullmatch(pair_id)):
        raise HTTPException(status_code=400, detail="Invalid session or pair id.")
    _, folder = _adapter(engine, voice_id, version)
    try:
        path = listening.audio(folder, session_id, pair_id, slot)
    except listening.InvalidVote as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    # A neutral file name: the response must not reveal which side it is.
    return FileResponse(path, media_type="audio/wav", filename=f"{pair_id}-{slot}.wav")


@router.post("/adapters/{engine}/{voice_id}/{version}/listening/{session_id}/votes")
async def listening_vote(engine: str, voice_id: str, version: str, session_id: str, body: VoteBody):
    from lingo.eval import listening

    if not (_SESSION.fullmatch(session_id) and _PAIR.fullmatch(body.pair_id)):
        raise HTTPException(status_code=400, detail="Invalid session or pair id.")
    adapter_id, _ = _adapter(engine, voice_id, version)
    try:
        listening.vote(adapter_id, session_id, body.pair_id, body.choice)
    except listening.InvalidVote as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    # Only the count: the running tally would tell a listener which slot was the new voice.
    return {"recorded": True, "votes": listening.verdict(adapter_id)["votes"]}


@router.get("/adapters/{engine}/{voice_id}/{version}/listening")
async def listening_verdict(engine: str, voice_id: str, version: str):
    from lingo.eval import listening

    adapter_id, _ = _adapter(engine, voice_id, version)
    return listening.verdict(adapter_id)
