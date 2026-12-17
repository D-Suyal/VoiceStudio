"""Directing plain text before speech: punctuation, emotion and pauses.

A teacher's text often arrives with no commas, no full stops and no emotion
labels. TTS engines take most of their pauses from punctuation, and Lingo
scripts need an emotion per line, so plain text came out as one flat run-on
line. The director turns it into a normal script:

1. **Punctuation.** A local language model (Ollama, default Qwen3) adds
   ``, । ? !`` where a teacher would pause, and every sentence it returns
   ends with one (``terminate``: models often leave the last stop out). It
   may not change a word: the words of its answer must equal the input's
   (``words``), else it is asked once more, else the rules below are used.
   The text is never reworded.
2. **Emotion.** The same answer gives each sentence one of the emotions in
   ``emotions.v1`` and an intensity, read from the whole paragraph.
3. **Speaking units.** Neighbouring sentences with the same emotion become
   one script line of at most ``MAX_UNIT_CHARS``, so the engine speaks them
   in one breath group with its own flow; lines change only at sentence ends.
4. **Pauses.** Each line gets ``pause_after_ms``: ``PAUSES`` by what follows
   (the next sentence, a new paragraph, a new topic). Commas inside a line
   are the engine's own short pauses. ``lingo.tts.assemble`` joins the lines.

Without the language model (not installed, not running, or an answer that
changed words) the rules direct the paragraph: existing punctuation and
length split it, and clear cues pick the emotion (questions, praise words,
reassurance, "!"); everything else is ``explaining``. The result says which
one directed each paragraph.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from dataclasses import dataclass, field

from lingo.core import taxonomy

DEFAULT_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3:8b"
#: Longest script line made by joining sentences (one is never split by this).
MAX_UNIT_CHARS = 200
#: Rules only: a sentence longer than this many words is split at commas or evenly.
MAX_SENTENCE_WORDS = 24
#: Silence after a line, by what comes next. Starting points for listening.
PAUSES = {"sentence": 350, "paragraph": 700, "topic": 900, "end": 0}
DEFAULT_EMOTION, DEFAULT_INTENSITY = "explaining", 2
LLM_TIMEOUT_S = 120.0

#: The only characters the language model may add, move or remove.
PUNCTUATION = ",.?!;:।॥—–-…\"'“”‘’()"
_PUNCT = re.compile("[" + re.escape(PUNCTUATION) + "]")
_TERMINATOR = re.compile(r"(?<=[.?!।॥])\s+")


class DirectorUnavailable(RuntimeError):
    """The language model gave no usable answer."""


class ModelUnreachable(DirectorUnavailable):
    """Ollama isn't running or refused the request: the rest of the text uses the rules."""


@dataclass(frozen=True)
class Sentence:
    text: str
    emotion: str = DEFAULT_EMOTION
    intensity: int = DEFAULT_INTENSITY
    new_topic: bool = False


@dataclass
class Paragraph:
    sentences: list[Sentence]
    source: str  # "llm:<model>" or "rules"
    warnings: list[str] = field(default_factory=list)


def words(text: str) -> list[str]:
    """The words of ``text``, ignoring the punctuation the model may change."""
    return [w.casefold() for w in _PUNCT.sub(" ", unicodedata.normalize("NFC", text)).split()]


def paragraphs(text: str) -> list[str]:
    """Paragraphs are separated by blank lines; single line breaks are spaces."""
    parts = re.split(r"\n\s*\n", text.replace("\r\n", "\n").strip())
    return [" ".join(p.split()) for p in parts if p.strip()]


# ── Rules ──────────────────────────────────────────────────────────────────

_QUESTION_START = ("क्या ", "कैसे ", "क्यों ", "कौन ", "कहाँ ", "कब ", "कितन", "what ", "why ", "how ",
                   "which ", "who ", "where ", "when ", "can you ", "do you ", "is it ")
_QUESTION_END = (" क्या", " ना", " है ना", " न")
_PRAISE = ("शाबाश", "बहुत बढ़िया", "बहुत अच्छे", "बहुत अच्छा किया", "बिल्कुल सही", "well done", "great job",
           "excellent", "perfect", "awesome", "very good", "good job")
_COMFORT = ("कोई बात नहीं", "चिंता मत", "घबराओ मत", "घबराइए मत", "don't worry", "it's okay", "its okay",
            "no problem")
_ENCOURAGE = ("आप कर सकते", "तुम कर सकते", "फिर से try", "try again", "you can do", "कोशिश कर")
_SERIOUS = ("ध्यान दें", "ध्यान रखें", "ध्यान रखना", "याद रखें", "याद रखना", "important", "remember",
            "never ", "कभी नहीं", "ज़रूरी")


def rule_emotion(sentence: str) -> tuple[str, int]:
    """A guess from clear cues only; anything else is explaining."""
    low = " " + sentence.casefold().strip() + " "
    stripped = low.strip()
    if any(cue in low for cue in _PRAISE):
        return "praising", 3 if stripped.endswith("!") else 2
    if any(cue in low for cue in _COMFORT):
        return "empathetic", 2
    if any(cue in low for cue in _ENCOURAGE):
        return "encouraging", 2
    if stripped.endswith("?") or stripped.startswith(_QUESTION_START) or \
            _PUNCT.sub("", stripped).endswith(_QUESTION_END):
        return "questioning", 2
    if any(cue in low for cue in _SERIOUS):
        return "serious", 2
    if stripped.endswith("!"):
        return "excited", 2
    return DEFAULT_EMOTION, DEFAULT_INTENSITY


def _split_long(sentence: str) -> list[str]:
    tokens = sentence.split()
    if len(tokens) <= MAX_SENTENCE_WORDS:
        return [sentence]
    if "," in sentence:
        pieces, current = [], []
        for chunk in re.split(r"(?<=,)\s+", sentence):
            if current and len(" ".join(current + [chunk]).split()) > MAX_SENTENCE_WORDS:
                pieces.append(" ".join(current))
                current = []
            current.append(chunk)
        pieces.append(" ".join(current))
        if len(pieces) > 1:
            return [p for piece in pieces for p in _split_long(piece)]
    count = -(-len(tokens) // MAX_SENTENCE_WORDS)
    size = -(-len(tokens) // count)
    return [" ".join(tokens[i:i + size]) for i in range(0, len(tokens), size)]


def rules(paragraph: str) -> Paragraph:
    sentences = []
    for part in _TERMINATOR.split(paragraph.strip()):
        for piece in _split_long(part.strip()):
            if piece:
                emotion, intensity = rule_emotion(piece)
                sentences.append(Sentence(piece, emotion, intensity))
    return Paragraph(sentences, "rules")


# ── Language model ─────────────────────────────────────────────────────────

SYSTEM = """You prepare a Hinglish (Hindi in Devanagari + English in Latin letters) teaching text for a \
text-to-speech voice of a teacher.

Do exactly two things:
1. Add punctuation where a teacher speaking naturally would pause or end a sentence, and split the \
paragraph into sentences:
   - "।" at the end of a Hindi sentence, "." after an English one, "!" for an exclamation.
   - "?" at the end of EVERY question, also one without क्या: "पानी किस temperature पर boil होता है?", \
"तैयार हैं?", "कैसे हैं आप सब?".
   - Commas at the short breath pauses inside a sentence. Put one after an opening word or clause \
(वाह, शाबाश, चलिए, हाँ, Hello बच्चों, पहला सवाल, जैसे, मतलब, अगर ... है, जब ... था), before तो, लेकिन, \
क्योंकि, बल्कि, जो, जिससे when they join two clauses, and between the items of a list.
   Example: अगर आपने homework कर लिया है तो चलिए अब हम अगला topic शुरू करते हैं
   becomes: अगर आपने homework कर लिया है, तो चलिए, अब हम अगला topic शुरू करते हैं।
2. For each sentence choose the teacher's emotion and intensity (1 slight, 2 clear, 3 strong):
{emotions}
   - "praising" only when the teacher praises the learner's work. Stating an answer or a fact is "explaining".
   - Greeting the class, starting a quiz or a favourite topic: "excited".
   - A sentence that asks the learner something, or asks them to think about it: "questioning".
   - A rule, warning or something to remember for the exam: "serious".
   - Comforting a learner who is struggling or made a mistake: "empathetic"; pushing them to try: "encouraging".

STRICT RULES:
- Never add, remove, change, translate or transliterate any word. Keep every word exactly as \
written, in the same order and the same script. You may only add punctuation.
- Use "new_topic": true only for a sentence that starts a clearly new topic.
- Most teaching sentences are "explaining". Choose another emotion only when the words call for it.
Answer with JSON only."""

_SCHEMA = {
    "type": "object",
    "properties": {
        "sentences": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "emotion": {"type": "string"},
                    "intensity": {"type": "integer"},
                    "new_topic": {"type": "boolean"},
                },
                "required": ["text", "emotion", "intensity"],
            },
        },
    },
    "required": ["sentences"],
}


def _emotion_list() -> str:
    return "\n".join(f'   - "{e["id"]}": {e["note"]}' for e in taxonomy.load("emotions.v1")["emotions"])


class Ollama:
    """Ollama's chat API with a JSON schema answer; the model stays loaded until ``release``."""

    def __init__(self, model: str | None = None, url: str | None = None):
        self.model = model or os.environ.get("LINGO_LLM_MODEL") or DEFAULT_MODEL
        self.url = (url or os.environ.get("LINGO_LLM_URL") or DEFAULT_URL).rstrip("/")

    def ask(self, messages: list[dict]) -> str:
        import httpx

        body = {"model": self.model, "messages": messages, "stream": False, "format": _SCHEMA,
                "think": False, "keep_alive": "5m", "options": {"temperature": 0, "num_ctx": 8192}}
        try:
            res = httpx.post(f"{self.url}/api/chat", json=body, timeout=LLM_TIMEOUT_S)
        except httpx.HTTPError as exc:
            raise ModelUnreachable(f"Ollama is not reachable at {self.url}: {exc}") from exc
        if res.status_code != 200:
            raise ModelUnreachable(f"Ollama answered {res.status_code}: {res.text[:200]}")
        return res.json().get("message", {}).get("content", "")

    def release(self) -> None:
        """Unload the model so the GPU is free for speech."""
        import httpx

        try:
            httpx.post(f"{self.url}/api/generate", json={"model": self.model, "keep_alive": 0}, timeout=30)
        except httpx.HTTPError:
            pass


_DEVANAGARI = re.compile("[\u0900-\u097F]")


_SPACE_BEFORE = re.compile(r"\s+([,.?!।॥;:])")
_DOUBLE_END = re.compile(r"([.?!।॥…])(?:\s*[.?!।॥])+")


def tidy(sentence: str) -> str:
    """No space before punctuation, one sentence-end mark: ``है ? ।`` -> ``है?``."""
    return _DOUBLE_END.sub(r"\1", _SPACE_BEFORE.sub(r"\1", " ".join(sentence.split())))


def terminate(sentence: str) -> str:
    """End a sentence with ``।`` (Hindi) or ``.``; the engine's sentence-end pause needs one."""
    sentence = tidy(sentence)
    if not sentence or sentence[-1] in ".?!।॥…":
        return sentence
    sentence = sentence.rstrip(",;:—–-")
    return sentence + ("।" if _DEVANAGARI.search(sentence) else ".")


def _read_answer(raw: str) -> tuple[list[Sentence], list[str]]:
    """The sentences of an answer, or ``ValueError`` if it isn't the JSON asked for."""
    try:
        items = json.loads(raw)["sentences"]
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError("the answer was not the JSON asked for") from exc
    known = set(taxonomy.emotion_ids())
    sentences, warnings = [], []
    for item in items:
        if not isinstance(item, dict):
            continue
        text = " ".join(str(item.get("text", "")).split())
        if not text:
            continue
        emotion = item.get("emotion")
        if emotion not in known:
            warnings.append(f"unknown emotion {emotion!r} became {DEFAULT_EMOTION}")
            emotion = DEFAULT_EMOTION
        intensity = item.get("intensity")
        intensity = intensity if intensity in (1, 2, 3) else DEFAULT_INTENSITY
        sentences.append(Sentence(terminate(text), emotion, intensity, bool(item.get("new_topic"))))
    if not sentences:
        raise ValueError("the answer had no sentences")
    return sentences, warnings


def _parse_answer(raw: str, paragraph: str) -> tuple[list[Sentence], list[str]]:
    """The sentences of an answer whose words equal the paragraph's, else ``ValueError``."""
    sentences, warnings = _read_answer(raw)
    got, want = words(" ".join(s.text for s in sentences)), words(paragraph)
    if got != want:
        raise ValueError(_word_difference(want, got))
    return sentences, warnings


def _word_difference(want: list[str], got: list[str]) -> str:
    for i, (a, b) in enumerate(zip(want, got)):
        if a != b:
            return f"word {i + 1} changed: {a!r} became {b!r}"
    if len(got) < len(want):
        return f"{len(want) - len(got)} word(s) dropped from {want[len(got)]!r}"
    return f"{len(got) - len(want)} word(s) added: {got[len(want)]!r}"


#: Share of the paragraph's words that must line up with the model's for a repair.
REPAIR_MIN_MATCH = 0.9


def _atoms(text: str) -> list[tuple[str, str]]:
    """``(word as written, punctuation after it)`` for each word of ``text``."""
    found: list[tuple[str, str]] = []
    for piece in re.findall(r"[^\s" + re.escape(PUNCTUATION) + r"]+|[" + re.escape(PUNCTUATION) + r"]+",
                            unicodedata.normalize("NFC", text)):
        if _PUNCT.fullmatch(piece[0]):
            if found:
                found[-1] = (found[-1][0], found[-1][1] + piece.strip())
        else:
            found.append((piece, ""))
    return found


def repair(paragraph: str, sentences: list[Sentence]) -> tuple[list[Sentence], int] | None:
    """The model's sentences rebuilt from the paragraph's own words, or None.

    The model's sentence breaks, punctuation and emotions are kept for every
    word that lines up with the paragraph; words it added are dropped and
    words it changed or dropped are written as the paragraph has them. None
    when too few words line up to trust the breaks.
    """
    from difflib import SequenceMatcher

    mine = _atoms(paragraph)
    theirs = [(word, punct, index) for index, s in enumerate(sentences) for word, punct in _atoms(s.text)]
    matcher = SequenceMatcher(a=[w.casefold() for w, _ in mine], b=[w.casefold() for w, _, _ in theirs],
                              autojunk=False)
    mapped: dict[int, int] = {}
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            mapped[block.a + k] = block.b + k
    if not mine or len(mapped) / len(mine) < REPAIR_MIN_MATCH:
        return None
    rebuilt: list[list[str]] = [[] for _ in sentences]
    current = 0
    for i, (word, _) in enumerate(mine):
        punct = ""
        if i in mapped:
            _, punct, current = theirs[mapped[i]]
        rebuilt[current].append(word + punct)
    fixed = [Sentence(terminate(" ".join(ws)), s.emotion, s.intensity, s.new_topic)
             for ws, s in zip(rebuilt, sentences) if ws]
    return fixed, len(mine) - len(mapped)


def direct_paragraph(paragraph: str, llm: Ollama, context: list[Sentence] = ()) -> Paragraph:
    """One paragraph through the model: retried once, then repaired; ``DirectorUnavailable`` if unusable."""
    user = paragraph
    if context:
        before = " ".join(f"{s.text} [{s.emotion}]" for s in context[-2:])
        user = f"(Previous sentences, for context only, do not repeat: {before})\n\nText:\n{paragraph}"
    messages = [{"role": "system", "content": SYSTEM.format(emotions=_emotion_list())},
                {"role": "user", "content": user}]
    problem = ""
    last: tuple[list[Sentence], list[str]] | None = None
    for _attempt in range(2):
        raw = llm.ask(messages)
        try:
            sentences, warnings = _parse_answer(raw, paragraph)
            return Paragraph(sentences, f"llm:{llm.model}", warnings)
        except ValueError as exc:
            problem = str(exc)
            try:
                last = _read_answer(raw)
            except ValueError:
                pass
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user", "content": f"That changed the text ({problem}). Answer again: "
                                                     "keep every word exactly as written, add only punctuation."}]
    repaired = repair(paragraph, last[0]) if last else None
    if repaired is not None:
        sentences, changed = repaired
        note = f"repaired: the model changed the text ({problem}); {changed} word(s) kept as written"
        return Paragraph(sentences, f"llm:{llm.model}", [*last[1], note])
    raise DirectorUnavailable(f"the model's answer changed the text twice ({problem})")


def direct(text: str, llm: Ollama | None = None, *, strict: bool = False) -> list[Paragraph]:
    """Every paragraph of ``text``, by the model where it can, else by the rules.

    ``strict``: an unreachable model raises ``ModelUnreachable`` instead of
    falling back to the rules (the app asks the user to start it instead).
    """
    found = []
    context: list[Sentence] = []
    model_down = llm is None
    for paragraph in paragraphs(text):
        result = None
        if not model_down:
            try:
                result = direct_paragraph(paragraph, llm, context)
            except DirectorUnavailable as exc:
                if strict and isinstance(exc, ModelUnreachable):
                    raise
                result = rules(paragraph)
                result.warnings.append(f"directed by rules: {exc}")
                model_down = isinstance(exc, ModelUnreachable)
        if result is None:
            result = rules(paragraph)
        found.append(result)
        context = result.sentences
    return found


# ── Script ─────────────────────────────────────────────────────────────────

def units(found: list[Paragraph]) -> list[dict]:
    """Script lines: same-emotion neighbours joined, each with its pause after."""
    lines: list[dict] = []
    for p_index, paragraph in enumerate(found):
        current: list[Sentence] = []

        def close(pause: str):
            lines.append({"text": " ".join(s.text for s in current), "emotion": current[0].emotion,
                          "intensity": current[0].intensity, "pause": pause})

        for sentence in paragraph.sentences:
            if current:
                same = (sentence.emotion, sentence.intensity) == (current[0].emotion, current[0].intensity)
                fits = len(" ".join(s.text for s in current)) + 1 + len(sentence.text) <= MAX_UNIT_CHARS
                if sentence.new_topic or not (same and fits):
                    close("topic" if sentence.new_topic else "sentence")
                    current = []
            current.append(sentence)
        if current:
            close("paragraph")
        if p_index + 1 < len(found) and found[p_index + 1].sentences and found[p_index + 1].sentences[0].new_topic:
            lines[-1]["pause"] = "topic"
    if lines:
        lines[-1]["pause"] = "end"
    return lines


def script_id_for(text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return f"scr_{int.from_bytes(digest[:4], 'big') % 100_000_000:08d}"


def script(text: str, llm: Ollama | None = None, *, script_id: str | None = None, title: str = "",
           numbers: str = "hi", strict: bool = False) -> dict:
    """A Lingo script (``script.schema.json``) for plain ``text``, with how it was directed."""
    if not text.strip():
        raise ValueError("There is no text to direct.")
    found = direct(text, llm, strict=strict)
    lines = units(found)
    sources = sorted({p.source for p in found})
    return {
        "id": script_id or script_id_for(text),
        "kind": "lesson",
        "language": "hi-en",
        "numbers": numbers,
        "title": title,
        "direction": {
            "source": sources[0] if len(sources) == 1 else "mixed",
            "paragraphs": [p.source for p in found],
            "warnings": [w for p in found for w in p.warnings],
        },
        "lines": [
            {"id": f"l{n:03d}", "text": line["text"], "emotion": line["emotion"],
             "intensity": line["intensity"], "pause_after_ms": PAUSES[line["pause"]]}
            for n, line in enumerate(lines, 1)
        ],
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(prog="python -m lingo.tts.director",
                                     description="Direct plain Hinglish text into a Lingo script.")
    parser.add_argument("text", nargs="?", help="the text; or use --file")
    parser.add_argument("--file", help="a UTF-8 text file; blank lines separate paragraphs")
    parser.add_argument("--out", help="write the script here instead of printing it")
    parser.add_argument("--model", help=f"Ollama model (default {DEFAULT_MODEL}, or LINGO_LLM_MODEL)")
    parser.add_argument("--rules", action="store_true", help="don't use the language model")
    parser.add_argument("--id", help="script id, scr_NNNN")
    args = parser.parse_args(argv)
    if args.file:
        with open(args.file, encoding="utf-8") as handle:
            text = handle.read()
    elif args.text:
        text = args.text
    else:
        parser.error("give the text or --file")
    llm = None if args.rules else Ollama(args.model)
    try:
        document = script(text, llm, script_id=args.id)
    finally:
        if llm is not None:
            llm.release()
    body = json.dumps(document, ensure_ascii=False, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(body + "\n")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(body)
    for warning in document["direction"]["warnings"]:
        print(f"warning: {warning}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
