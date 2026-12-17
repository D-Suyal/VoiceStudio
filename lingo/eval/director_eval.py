"""How well the director directs plain text, against the answer key.

``director_set.v1.json`` holds teaching paragraphs as a teacher would say
them: punctuated sentences, each with an emotion. The director gets the same
words with every punctuation mark removed, and its answer is compared word by
word (the words always match, ``lingo.tts.director`` guarantees it):

* ``sentence_f1``: sentence ends inside a paragraph, where the long pauses go;
* ``comma_f1``: commas inside sentences, the short breath pauses;
* ``question_recall``: sentences the key ends with ``?`` that the director also asks;
* ``emotion_accuracy``: share of words whose sentence has the key's emotion;
* ``model_share``: share of paragraphs the model directed (the rest fell back to rules).

    python -m lingo.eval.director_eval --model qwen3:8b
    python -m lingo.eval.director_eval --rules
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from lingo.tts import director

SET = Path(__file__).resolve().with_name("director_set.v1.json")


@dataclass
class Word:
    word: str
    after: str  # punctuation right after the word
    sentence_end: bool
    emotion: str


def plain(sentences: list[str]) -> str:
    """The sentences as the director receives them: no punctuation at all."""
    text = " ".join(sentences)
    for mark in director.PUNCTUATION:
        text = text.replace(mark, " ")
    return " ".join(text.split())


def labelled(sentences: list[tuple[str, str]]) -> list[Word]:
    """Each word of ``(text, emotion)`` sentences with the punctuation after it."""
    found: list[Word] = []
    for text, emotion in sentences:
        start = len(found)
        for token in text.split():
            pieces = director.words(token)
            if not pieces:
                if found:
                    found[-1].after += token
                continue
            for piece in pieces:
                found.append(Word(piece, "", False, emotion))
            tail = ""
            for char in reversed(token):
                if char in director.PUNCTUATION:
                    tail = char + tail
                else:
                    break
            found[-1].after += tail
        if len(found) > start:
            found[-1].sentence_end = True
    return found


def _f1(gold: set[int], got: set[int]) -> dict:
    hit = len(gold & got)
    precision = hit / len(got) if got else (1.0 if not gold else 0.0)
    recall = hit / len(gold) if gold else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}


def compare(key: list[Word], got: list[Word]) -> dict:
    if [w.word for w in key] != [w.word for w in got]:
        raise ValueError("the directed words differ from the key's")
    last = len(key) - 1
    ends = lambda ws: {i for i, w in enumerate(ws) if w.sentence_end and i != last}  # noqa: E731
    commas = lambda ws: {i for i, w in enumerate(ws) if "," in w.after and not w.sentence_end}  # noqa: E731
    questions = {i for i, w in enumerate(key) if "?" in w.after}
    asked = {i for i, w in enumerate(got) if "?" in w.after}
    return {
        "words": len(key),
        "sentence": _f1(ends(key), ends(got)),
        "comma": _f1(commas(key), commas(got)),
        "questions": len(questions), "questions_found": len(questions & asked),
        "emotion_hits": sum(a.emotion == b.emotion for a, b in zip(key, got)),
    }


def evaluate(llm: director.Ollama | None, items: list[dict] | None = None) -> dict:
    items = items if items is not None else json.loads(SET.read_text(encoding="utf-8"))["items"]
    rows = []
    for item in items:
        text = "\n\n".join(plain([s[0] for s in p]) for p in item["paragraphs"])
        found = director.direct(text, llm)
        key = [w for p in item["paragraphs"] for w in labelled([(s[0], s[1]) for s in p])]
        got = [w for p in found for w in labelled([(s.text, s.emotion) for s in p.sentences])]
        row = {"id": item["id"], "kind": item["kind"], **compare(key, got),
               "sources": [p.source for p in found], "warnings": [w for p in found for w in p.warnings],
               "directed": [[s.text, s.emotion, s.intensity] for p in found for s in p.sentences]}
        rows.append(row)
    return {"model": llm.model if llm else "rules", "summary": summary(rows), "items": rows}


def summary(rows: list[dict]) -> dict:
    def mean(key, part):
        return round(sum(r[key][part] for r in rows) / len(rows), 3)

    words = sum(r["words"] for r in rows)
    paragraphs = [s for r in rows for s in r["sources"]]
    questions = sum(r["questions"] for r in rows)
    return {
        "items": len(rows),
        "sentence_f1": mean("sentence", "f1"),
        "comma_f1": mean("comma", "f1"),
        "question_recall": round(sum(r["questions_found"] for r in rows) / questions, 3) if questions else None,
        "emotion_accuracy": round(sum(r["emotion_hits"] for r in rows) / words, 3),
        "model_share": round(sum(s != "rules" for s in paragraphs) / len(paragraphs), 3),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys
    import time

    parser = argparse.ArgumentParser(prog="python -m lingo.eval.director_eval")
    parser.add_argument("--model", help=f"Ollama model (default {director.DEFAULT_MODEL})")
    parser.add_argument("--rules", action="store_true", help="score the rules alone")
    parser.add_argument("--out", help="write the full report (JSON) here")
    args = parser.parse_args(argv)
    llm = None if args.rules else director.Ollama(args.model)
    started = time.perf_counter()
    try:
        report = evaluate(llm)
    finally:
        if llm is not None:
            llm.release()
    report["seconds"] = round(time.perf_counter() - started, 1)
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps({"model": report["model"], "seconds": report["seconds"], **report["summary"]}, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
