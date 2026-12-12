"""One GPU job at a time: while a voice trains, nothing else loads a model.

Training takes most of a 16 GB card. Without this lock a ``/generate``
request during training would load a TTS model next to it and run the card
out of memory, failing both. ``claim`` is taken by a training job before it
frees the GPU; ``/generate`` answers 409 while it is held.
"""

from __future__ import annotations

import threading

_lock = threading.Lock()
_holder: str | None = None


class Busy(RuntimeError):
    pass


def claim(holder: str) -> None:
    global _holder
    with _lock:
        if _holder is not None:
            raise Busy(f"The GPU is busy: {_holder}. Wait for it to finish or cancel it.")
        _holder = holder


def release(holder: str) -> None:
    global _holder
    with _lock:
        if _holder == holder:
            _holder = None


def holder() -> str | None:
    with _lock:
        return _holder
