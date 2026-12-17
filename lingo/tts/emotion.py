"""Turning one of our emotions into what a given engine understands.

The mapping lives in ``taxonomies/emotion_map.v1.json`` so the listening test
(Track 1.7) can retune it without code changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lingo.core import taxonomy

MAP_NAME = "emotion_map.v1"


@dataclass(frozen=True)
class EngineEmotion:
    """How a line's emotion is delivered to the engine.

    ``method`` is "instruct" (a written direction sent as ``emotion``),
    "exaggeration" (numeric controls in ``params``) or "emotion_reference"
    (the voice's reference clip recorded in that emotion).

    ``reference_first``: when the voice has a clip recorded in the line's
    emotion, the engine is given that clip instead, because these engines copy
    the delivery of their reference far more strongly than they follow a
    written direction or a numeric control.

    ``steady_direction``: the direction sent in place of an empty one when a
    passage is spoken from one clip (``lingo.tts.runner``), so every line uses
    the clip the same way.
    """

    method: str
    direction: str = ""
    params: dict = field(default_factory=dict)
    reference_first: bool = False
    steady_direction: str = ""


class UnsupportedEngine(LookupError):
    pass


def for_engine(engine: str, emotion: str, intensity: int) -> EngineEmotion:
    mapping = taxonomy.load(MAP_NAME)
    spec = mapping["engines"].get(engine)
    if spec is None:
        raise UnsupportedEngine(f"No emotion mapping for engine {engine!r}")
    method = spec["method"]
    reference_first = bool(spec.get("reference_first", False))
    if method == "instruct":
        phrase = spec["emotions"].get(emotion, "")
        word = mapping["intensity_words"][str(intensity)]
        return EngineEmotion(method, direction=f"{word}{phrase}" if phrase else "",
                             reference_first=reference_first,
                             steady_direction=spec.get("steady_direction", ""))
    if method == "exaggeration":
        scale = spec["intensity_scale"][str(intensity)]
        base = spec["emotions"][emotion]
        exaggeration = round(min(2.0, base["exaggeration"] * scale), 3)
        return EngineEmotion(method, params={"exaggeration": exaggeration},
                             reference_first=reference_first)
    return EngineEmotion(method)


def supported_engines() -> list[str]:
    return sorted(taxonomy.load(MAP_NAME)["engines"])
