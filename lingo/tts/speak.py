"""Directed takes for the app's Voice Cloning screen: plain text in, one take out.

With "Auto pauses & emotion" on, the clone screen sends its usual
``/generate`` form here instead. The text goes through the director
(``lingo.tts.director``: punctuation, an emotion per sentence, pauses), then
every line is rendered by ``/generate`` itself with the screen's own voice and
settings, only the text, its emotion and one seed changed:

* one voice: every line uses the same voice (the screen's saved voice or clip)
  and the same seed, so the voice doesn't change at the pauses;
* each line's emotion goes in ``/generate``'s ``emotion`` field, which every
  engine applies its own way (``services.expression.apply_span_emotion``);
  Chatterbox (Hindi) gets its exaggeration instead (``lingo.tts.emotion``);
* the lines are joined with the planned pauses, the takes' own room tone and
  matched tone (``lingo.tts.assemble.join``).

The caller turns the result into one ordinary take in the app's history and
removes the per-line takes. The model must be running: without it the caller
asks the user to start it (``lingo.tts.ollama_service``), never quietly falls
back to rules.
"""

from __future__ import annotations

import io
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from lingo.tts import director
from lingo.tts import emotion as emotion_map

#: Fields of the screen's form that don't carry over to a single line: the
#: text and emotion are the line's own, one seed is shared, a whole-take
#: duration or paragraph gap can't apply to a line, and lines aren't streamed.
DROPPED_FIELDS = frozenset({
    "text", "emotion", "emo_text", "emo_vector", "emo_alpha", "use_emo_text", "seed",
    "stream", "duration", "paragraph_gap_ms",
})
#: Engine whose written directions describe an emotion in words; used for any
#: engine that takes a written emotion (VoxCPM2, CosyVoice 3, IndexTTS2's text).
WORDED = "voxcpm2"

#: (form fields, uploads {field: (filename, bytes, content type)}) ->
#: (WAV bytes, response headers). Raises on a failed line.
Synthesize = Callable[[dict, dict], Awaitable[tuple[bytes, dict]]]


@dataclass
class Directed:
    """The joined take and everything needed to save it."""

    audio: object  # mono float32 numpy array
    rate: int
    script: dict
    text: str  # the directed text, as spoken
    line_take_ids: list[str] = field(default_factory=list)
    seed: int = 0


def emotion_fields(engine: str | None, emotion: str, intensity: int) -> dict:
    """The ``/generate`` fields that give one line its emotion on ``engine``."""
    try:
        delivery = emotion_map.for_engine(engine or "", emotion, intensity)
    except emotion_map.UnsupportedEngine:
        delivery = None
    if delivery is not None and delivery.method == "exaggeration":
        from engines.chatterbox_hi import exaggeration_to_alpha

        return {"emotion": emotion, "emo_alpha": str(exaggeration_to_alpha(delivery.params["exaggeration"]))}
    worded = emotion_map.for_engine(WORDED, emotion, intensity)
    # Neutral still gets a direction, so every line uses the voice the same way.
    phrase = worded.direction or worded.steady_direction
    return {"emotion": phrase} if phrase else {}


def spoken_text(document: dict) -> str:
    """The directed lines as one text: paragraphs apart, sentences joined."""
    parts: list[str] = []
    for line in document["lines"]:
        parts.append(line["text"])
        pause = line.get("pause_after_ms") or 0
        parts.append("\n\n" if pause >= director.PAUSES["paragraph"] else " ")
    return "".join(parts).strip()


def _seed(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return random.randrange(1, 2**31 - 1)


def direct(text: str, llm: director.Ollama, numbers: str = "hi") -> dict:
    """The script for ``text``; raises ``director.ModelUnreachable`` when the model is down."""
    try:
        return director.script(text, llm, numbers=numbers, strict=True)
    finally:
        llm.release()  # free the GPU for speech


async def render(document: dict, fields: dict, uploads: dict, synthesize: Synthesize,
                 *, stop: Callable[[], Awaitable[bool]] | None = None,
                 take_ids: list[str] | None = None) -> Directed:
    """Every line through ``synthesize`` with one voice and seed, joined into one take.

    ``take_ids`` collects each line's history take as it is made, so the
    caller can remove them even when a later line fails.
    """
    import numpy as np
    import soundfile as sf

    from lingo.tts import assemble, hinglish

    engine = fields.get("engine") or None
    base = {k: v for k, v in fields.items() if k not in DROPPED_FIELDS}
    seed = _seed(fields.get("seed"))
    take_ids = [] if take_ids is None else take_ids
    voices, rate = [], None
    result = Directed(audio=None, rate=0, script=document, text=spoken_text(document),
                      line_take_ids=take_ids, seed=seed)
    for line in document["lines"]:
        if stop is not None and await stop():
            raise RenderStopped("The take was cancelled.")
        text = line["text"]
        if engine in hinglish.ENGINES:
            text, _ = hinglish.convert(text)  # this engine reads only Indian scripts
        form = {**base, "text": text, "seed": str(seed),
                **emotion_fields(engine, line["emotion"], line["intensity"])}
        audio, headers = await synthesize(form, uploads)
        headers = {k.lower(): v for k, v in headers.items()}
        if headers.get("x-audio-id"):
            take_ids.append(headers["x-audio-id"])
        samples, sr = sf.read(io.BytesIO(audio), dtype="float32", always_2d=True)
        if rate is None:
            rate = sr
        elif sr != rate:
            raise RenderFailed(f"Line {line['id']} came back at {sr} Hz, the others at {rate} Hz.")
        voices.append(np.ascontiguousarray(samples.mean(axis=1)))
    pauses = [line.get("pause_after_ms") or 0 for line in document["lines"]]
    joined, _, _ = assemble.join(voices, rate, pauses)
    result.audio, result.rate = joined.astype(np.float32), rate
    return result


class RenderFailed(RuntimeError):
    pass


class RenderStopped(RuntimeError):
    pass
