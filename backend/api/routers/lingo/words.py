"""English words of Hinglish scripts and their Devanagari spellings
(lingo/tts/hinglish.py): list them, correct or confirm one, undo a correction."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

router = APIRouter(prefix="/hinglish-words")


class WordBody(BaseModel):
    spelling: str = Field(..., min_length=1, max_length=160)
    reviewed: bool = True


def _words():
    from lingo.tts import hinglish

    return hinglish


@router.get("")
async def list_words():
    words = await run_in_threadpool(_words().listing)
    return {"words": words, "unreviewed": sum(1 for w in words if not w["reviewed"])}


@router.put("/{word}")
async def put_word(word: str, body: WordBody):
    hinglish = _words()
    try:
        return await run_in_threadpool(hinglish.save, word, body.spelling.strip(), body.reviewed)
    except hinglish.InvalidWord as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.delete("/{word}")
async def delete_word(word: str):
    hinglish = _words()
    try:
        removed = await run_in_threadpool(hinglish.remove, word)
    except hinglish.InvalidWord as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not removed:
        raise HTTPException(status_code=404, detail="That word has no saved spelling.")
    return {"deleted": True}
