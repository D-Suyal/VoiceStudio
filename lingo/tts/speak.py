"""Directed takes for the app's Voice Cloning screen: plain text in, one take out.

With "Auto pauses & emotion" on, the clone screen sends its usual
``/generate`` form here instead. The text goes through the director
(``lingo.tts.director``), which adds the punctuation a person would type
(``।``, ``,``, ``?``, ``!``) and paragraph breaks, without changing a word. The
directed text is then spoken by ``/generate`` **in one take**, with the
screen's own voice and settings, exactly as if the user had typed that
punctuation:

* the engine places its pauses from the punctuation, the way it does for
  punctuated text, and the voice stays one continuous take;
* a paragraph break becomes ``/generate``'s own paragraph gap;
* emotion comes from the words and the director's ``!`` and ``?``, as in any
  take; the screen's own emotion settings are kept;
* pauses the engine adds where the text has no mark are shortened afterwards
  (``lingo.tts.pauses``).

Rendering each sentence separately and joining them (the first version) made
pauses longer and stiffer than typed punctuation, and the voice changed a
little at every join.

The model must be running: without it the caller asks the user to start it
(``lingo.tts.ollama_service``), never quietly falls back to rules.
"""

from __future__ import annotations

from lingo.tts import director

#: Fields of the screen's form that don't carry over: the text is the directed
#: one, and a directed take comes back whole, never streamed.
REPLACED_FIELDS = frozenset({"text", "stream"})


def spoken_text(document: dict) -> str:
    """The directed lines as one text: paragraphs apart, sentences joined."""
    parts: list[str] = []
    for line in document["lines"]:
        parts.append(line["text"])
        pause = line.get("pause_after_ms") or 0
        parts.append("\n\n" if pause >= director.PAUSES["paragraph"] else " ")
    return "".join(parts).strip()


def one_take_form(document: dict, fields: dict, engine: str | None) -> dict:
    """The screen's ``/generate`` form with the directed text in place of the typed one."""
    from lingo.tts import hinglish

    text = spoken_text(document)
    if engine in hinglish.ENGINES:
        text, _ = hinglish.convert(text)  # this engine reads only Indian scripts
    return {**{k: v for k, v in fields.items() if k not in REPLACED_FIELDS}, "text": text}


def _seed(value) -> int:
    import random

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


class RenderFailed(RuntimeError):
    pass


class RenderStopped(RuntimeError):
    pass
