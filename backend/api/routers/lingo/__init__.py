"""Lingo: Hinglish teaching audio and avatar animation (fork-only).

Every Lingo route is an operator tool (it renders, imports recordings and
trains models), so the whole package sits behind the admin gate: loopback on
the desktop, the API key on a server.
"""

from __future__ import annotations

from api.dependencies import require_admin
from fastapi import APIRouter, Depends

from .status import router as _status_router
from .tasks import router as _tasks_router
from .tts import router as _tts_router
from .styles import router as _styles_router
from .voices import router as _voices_router
from .settings import router as _settings_router
from .train import router as _train_router
from .eval import router as _eval_router
from .words import router as _words_router
from .data import router as _data_router

router = APIRouter(prefix="/lingo", tags=["lingo"], dependencies=[Depends(require_admin)])
router.include_router(_status_router)
router.include_router(_tasks_router)
router.include_router(_tts_router)
router.include_router(_styles_router)
router.include_router(_voices_router)
router.include_router(_settings_router)
router.include_router(_train_router)
router.include_router(_eval_router)
router.include_router(_words_router)
router.include_router(_data_router)
