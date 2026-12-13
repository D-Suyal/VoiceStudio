"""Word timings (plan Track 4.4): when is each word of a known text spoken?

Forced alignment with a Hindi CTC model, ``ai4bharat/indicwav2vec-hindi``
(Apache-2.0, a wav2vec2 that outputs Devanagari characters every 20 ms). The
text is known (the script line, read as spoken: numbers as words), so the
model only has to find where each character falls, not recognise anything.

Hinglish has English words in Latin script; the model reads Devanagari only.
Each English word is aligned as its reviewed Devanagari spelling
(``lingo.tts.hinglish``: "class" is aligned as क्लास), and keeps its own
spelling and ``lang: "en"`` in the result. Every word gets a ``score``, the
model's average confidence in its characters (0–1): a low score means the
audio didn't say that word there (the teacher went off-script, or a take
garbled it).

Long recordings are scored in overlapping chunks, so a whole take fits in
memory; the alignment itself runs over the whole take at once.
"""

from __future__ import annotations

import json
import re
import threading
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lingo.tts import hinglish

#: The model and its reviewed revision (backend/config/model_licenses.json).
REPO = "ai4bharat/indicwav2vec-hindi"
FILES = ("config.json", "preprocessor_config.json", "vocab.json", "special_tokens_map.json",
         "tokenizer_config.json", "pytorch_model.bin")
RATE = 16_000
CHUNK_S, CONTEXT_S = 20.0, 1.0
#: Everything but letters, digits, Devanagari letters and signs, and apostrophes. The danda
#: (U+0964, U+0965) and the abbreviation sign (U+0970) are punctuation although they sit in the
#: Devanagari block.
_PUNCTUATION = re.compile("[^\\w\u0900-\u0963\u0966-\u096F\u0971-\u097F'\u2019]+")
_LATIN = re.compile(r"[A-Za-z]")


@dataclass(frozen=True)
class Char:
    """One aligned character of the model's spelling (Devanagari), and the word it belongs to."""

    char: str
    start: float
    end: float
    score: float
    word: int


class AlignerUnavailable(RuntimeError):
    pass


class AlignError(RuntimeError):
    pass


@dataclass(frozen=True)
class Word:
    word: str            # as spoken (the transcript's word)
    start: float
    end: float
    score: float
    lang: str = "hi"

    def as_dict(self) -> dict:
        out = {"w": self.word, "start": round(self.start, 3), "end": round(self.end, 3),
               "score": round(self.score, 3)}
        if self.lang == "en":
            out["lang"] = "en"
        return out


# ── Text ─────────────────────────────────────────────────────────────────────

def words_of(text: str) -> list[str]:
    """The spoken words of ``text``: split on spaces, punctuation stripped from the edges."""
    found = []
    for token in text.split():
        word = _PUNCTUATION.sub("", token)
        if word:
            found.append(word)
    return found


def model_spelling(word: str, vocabulary: set[str], custom: dict | None = None) -> str:
    """``word`` in the characters the model knows: English via its Devanagari spelling."""
    if _LATIN.search(word):
        word = hinglish.spell(word, custom if custom is not None else {})["spelling"]
    word = unicodedata.normalize("NFC", word)
    out = []
    for char in word:
        if char in vocabulary:
            out.append(char)
            continue
        # A precomposed nukta letter (क़) the model only knows as क + ़.
        out.extend(part for part in unicodedata.normalize("NFD", char) if part in vocabulary)
    return "".join(out)


# ── The model ────────────────────────────────────────────────────────────────

def _local_dir() -> Path:
    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE
    from services.hf_revisions import installed_revision
    from services.model_acceptance import ensure_accepted

    ensure_accepted([REPO])
    revision = installed_revision(REPO, HF_HUB_CACHE)
    try:
        return Path(snapshot_download(REPO, revision=revision, allow_patterns=list(FILES), local_files_only=True))
    except Exception as exc:  # noqa: BLE001 — any miss means "not downloaded"
        raise AlignerUnavailable("The word-timing model isn't downloaded: run "
                                 "python -m lingo.data install-aligner first.") from exc


def installed() -> bool:
    try:
        folder = _local_dir()
    except Exception:  # noqa: BLE001 — not downloaded, or refused by the licence gate
        return False
    return all((folder / name).is_file() for name in FILES)


def install() -> Path:
    """Download the model at its reviewed revision (gated: accept its terms on huggingface.co first)."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE
    from services import token_resolver
    from services.hf_revisions import remember_revision, revision_for
    from services.model_acceptance import ensure_accepted

    ensure_accepted([REPO])
    revision = revision_for(REPO)
    resolved = token_resolver.resolve()
    try:
        folder = snapshot_download(REPO, revision=revision, allow_patterns=list(FILES), cache_dir=HF_HUB_CACHE,
                                   token=resolved.token if resolved else None)
    except Exception as exc:  # noqa: BLE001 — explain the usual cause
        if "gated" in str(exc).lower() or "403" in str(exc):
            raise AlignerUnavailable(
                f"Hugging Face refused the download: accept the terms of {REPO} on huggingface.co with the "
                "account whose token is in Settings → Credentials, then try again.") from exc
        raise
    remember_revision(REPO, revision, HF_HUB_CACHE)
    return Path(folder)


class Aligner:
    """The CTC model and its character vocabulary; ``model`` may be injected for tests."""

    def __init__(self, folder: Path | None = None, *, model=None, vocabulary: dict[str, int] | None = None,
                 blank: str = "<pad>", delimiter: str = "|"):
        self._lock = threading.Lock()
        if model is None:
            folder = folder or _local_dir()
            vocabulary = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
            special = json.loads((folder / "special_tokens_map.json").read_text(encoding="utf-8"))
            config = json.loads((folder / "tokenizer_config.json").read_text(encoding="utf-8"))
            blank = _token(special.get("pad_token")) or blank
            delimiter = config.get("word_delimiter_token") or delimiter
            import torch
            from transformers import Wav2Vec2ForCTC

            model = Wav2Vec2ForCTC.from_pretrained(str(folder))
            model.eval()
            if torch.cuda.is_available():
                model = model.to("cuda")
        self.model = model
        self.vocabulary = vocabulary
        self.blank = vocabulary[blank]
        self.delimiter = vocabulary[delimiter]
        self.characters = {c for c in vocabulary if len(c) == 1 and c != delimiter}

    def emissions(self, audio: np.ndarray):
        """Log-probabilities (frames × vocabulary) for 16 kHz mono ``audio``, in overlapping chunks."""
        import torch

        device = next(self.model.parameters()).device if hasattr(self.model, "parameters") else "cpu"
        audio = np.asarray(audio, dtype=np.float32)
        chunk, context = int(CHUNK_S * RATE), int(CONTEXT_S * RATE)
        pieces = []
        with self._lock, torch.inference_mode():
            for start in range(0, max(1, len(audio)), chunk):
                lo, hi = max(0, start - context), min(len(audio), start + chunk + context)
                window = audio[lo:hi]
                window = (window - window.mean()) / (window.std() + 1e-7)  # the model's own normalisation
                logits = self.model(torch.from_numpy(window)[None].to(device)).logits[0]
                per_sample = logits.shape[0] / len(window)
                keep_from = round((start - lo) * per_sample)
                keep_to = round((min(start + chunk, len(audio)) - lo) * per_sample)
                pieces.append(torch.log_softmax(logits[keep_from:keep_to].float(), dim=-1).cpu())
        return torch.cat(pieces)

    def align(self, audio: np.ndarray, words: list[str], *, custom: dict | None = None) -> list[Word]:
        """When each of ``words`` (as spoken, Hinglish) is said in ``audio`` (16 kHz mono)."""
        return self.align_detailed(audio, words, custom=custom)[0]

    def align_detailed(self, audio: np.ndarray, words: list[str], *,
                       custom: dict | None = None) -> tuple[list[Word], list[Char]]:
        """The words, and every aligned character with its time (lip sync reads these)."""
        import torch
        import torchaudio.functional as F

        spelled = [(word, model_spelling(word, self.characters, custom)) for word in words]
        kept = [(word, spelling) for word, spelling in spelled if spelling]
        if not kept:
            raise AlignError("None of the words can be aligned (no Devanagari or known English spelling).")
        targets = []
        for index, (_, spelling) in enumerate(kept):
            if index:
                targets.append(self.delimiter)
            targets.extend(self.vocabulary[c] for c in spelling)
        log_probs = self.emissions(audio)
        if log_probs.shape[0] < len(targets):
            raise AlignError(f"The audio is too short ({len(audio) / RATE:.2f} s) for {len(kept)} words.")
        labels, scores = F.forced_align(log_probs[None], torch.tensor([targets], dtype=torch.int32), blank=self.blank)
        spans = F.merge_tokens(labels[0], scores[0].exp(), blank=self.blank)
        frame_s = len(audio) / RATE / log_probs.shape[0]
        result, letters, span_index = [], [], 0
        for number, (word, spelling) in enumerate(kept):
            chars = [s for s in spans[span_index:span_index + len(spelling)]]
            span_index += len(spelling)
            if span_index < len(spans) and spans[span_index].token == self.delimiter:
                span_index += 1
            result.append(Word(word, chars[0].start * frame_s, chars[-1].end * frame_s,
                               float(np.mean([c.score for c in chars])),
                               "en" if _LATIN.search(word) else "hi"))
            letters += [Char(letter, span.start * frame_s, span.end * frame_s, float(span.score), number)
                        for letter, span in zip(spelling, chars)]
        return refine(result, audio), letters


#: Word-edge refinement: a CTC model marks a word from its first character's
#: spike to its last one's, so ends come out early (measured: the last word ended
#: 60-250 ms before the sound did). Each edge moves to where the word's sound
#: starts and stops (10 ms energy frames above the speech threshold), at most
#: EDGE_REACH_S, never into a neighbouring word.
ENVELOPE_S = 0.01
EDGE_REACH_S = 0.3
SPEECH_OVER_FLOOR_DB = 15.0


def _speech_frames(audio: np.ndarray) -> np.ndarray:
    hop = int(ENVELOPE_S * RATE)
    frames = audio[: len(audio) // hop * hop].reshape(-1, hop) if len(audio) >= hop else audio[None, :]
    level = 20 * np.log10(np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)) + 1e-9)
    floor = np.percentile(level, 10)
    threshold = max(floor + SPEECH_OVER_FLOOR_DB, level.max() - 45.0)
    return level >= threshold


def refine(words: list[Word], audio: np.ndarray) -> list[Word]:
    """Move each word's edges to where its sound starts and stops (see above)."""
    if not words:
        return words
    speech = _speech_frames(np.asarray(audio, dtype=np.float32))
    last = len(speech)
    reach = int(EDGE_REACH_S / ENVELOPE_S)
    out = []
    for index, word in enumerate(words):
        lo_limit = out[-1].end if out else 0.0
        hi_limit = words[index + 1].start if index + 1 < len(words) else last * ENVELOPE_S
        start_frame = int(word.start / ENVELOPE_S)
        end_frame = min(last, max(start_frame + 1, int(np.ceil(word.end / ENVELOPE_S))))
        floor = max(int(np.ceil(lo_limit / ENVELOPE_S)), start_frame - reach)
        while start_frame > floor and speech[start_frame - 1]:
            start_frame -= 1
        ceiling = min(int(hi_limit / ENVELOPE_S), end_frame + reach, last)
        while end_frame < ceiling and speech[end_frame]:
            end_frame += 1
        start = max(lo_limit, min(word.start, start_frame * ENVELOPE_S))
        end = max(start + ENVELOPE_S, min(hi_limit, max(word.end, end_frame * ENVELOPE_S)))
        out.append(Word(word.word, start, end, word.score, word.lang))
    return out


def _token(value) -> str | None:
    if isinstance(value, dict):
        return value.get("content")
    return value if isinstance(value, str) else None


_shared: Aligner | None = None
_shared_lock = threading.Lock()


def shared() -> Aligner:
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = Aligner()
        return _shared


def release() -> None:
    global _shared
    with _shared_lock:
        _shared = None
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


# ── Takes ────────────────────────────────────────────────────────────────────

def transcript(audio: np.ndarray, lines: list[dict], aligner: Aligner, *, custom: dict | None = None) -> dict:
    """``transcript.json`` (data-spec §6.6) for ``lines`` ({"id", "text", "spoken"}) said in ``audio``."""
    spoken = [(line, words_of(line["spoken"])) for line in lines]
    flat = [word for _, words in spoken for word in words]
    timed = aligner.align(audio, flat, custom=custom)  # in order; words that can't be spelled are left out
    sentences = []
    position = 0
    for line, words in spoken:
        mine = []
        for word in words:
            if position < len(timed) and timed[position].word == word:
                mine.append(timed[position])
                position += 1
        sentence = {"id": line["id"], "text": line["text"], "spoken": line["spoken"],
                    "words": [w.as_dict() for w in mine]}
        sentence["start"] = mine[0].as_dict()["start"] if mine else 0.0
        sentence["end"] = mine[-1].as_dict()["end"] if mine else 0.0
        sentences.append(sentence)
    return {"format": "lingo.transcript/1", "language": "hi-en",
            "sentences": [{k: s[k] for k in ("id", "start", "end", "text", "spoken", "words")} for s in sentences]}


def take_lines(take_doc: dict, script_doc: dict, normalize) -> list[dict]:
    """The take's lines with their script text and how they are spoken (numbers as words)."""
    by_id = {line["id"]: line for line in script_doc["lines"]}
    numbers = script_doc.get("numbers", "hi")
    return [{"id": line_id, "text": by_id[line_id]["text"],
             "spoken": normalize(by_id[line_id]["text"], "hi" if numbers == "hi" else "en")}
            for line_id in take_doc["lines"]]


def align_take(take_folder: Path, root: Path, aligner: Aligner, normalize, *, custom: dict | None = None) -> dict:
    """Write the take's ``derived/transcript.json`` and its sentence clips; returns a summary."""
    from lingo.data import master, media

    take_doc = json.loads((take_folder / "take.json").read_text(encoding="utf-8"))
    script_doc = json.loads((root / "scripts" / f"{take_doc['script']}.json").read_text(encoding="utf-8"))
    audio_path = take_folder / "derived" / "audio.wav"
    if not audio_path.is_file():
        raise AlignError("The take has no derived/audio.wav: process it first.")
    doc = transcript(media.audio(audio_path, RATE), take_lines(take_doc, script_doc, normalize), aligner,
                     custom=custom)
    (take_folder / "derived" / "transcript.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2),
                                                             encoding="utf-8")
    master.write_segments(audio_path, take_folder / "derived" / "transcript.json", take_folder / "derived" / "segments")
    scores = [w["score"] for s in doc["sentences"] for w in s["words"]]
    doubtful = [f"{s['id']}:{w['w']}" for s in doc["sentences"] for w in s["words"] if w["score"] < DOUBTFUL_SCORE]
    return {"take": take_doc["id"], "words": len(scores),
            "mean_score": round(float(np.mean(scores)), 3) if scores else None, "doubtful": doubtful}


#: A word aligned with less confidence than this is listed for a person to check.
DOUBTFUL_SCORE = 0.2
