"""Reference feel: one recording in, every take in its voice *and* its delivery.

A voice clone copies the timbre of its clip; how the clip was spoken (its
pace, its pauses, how it sounds when it praises or explains) is what makes a
take feel like the same person. This module learns that from one reference
recording and reproduces it:

1. **Analyse** (``analyse``): the recording is transcribed with timings, cut
   at its own pauses into clips of a few seconds, and every clip gets the
   emotion of what it says (the director's model). From the whole recording
   come its speaking pace (syllables a second of speech) and its pauses: how
   long the speaker rests after a sentence, after a clause, at a new topic.
   The result is a *style*: ``<DATA_DIR>/lingo/styles/<style_id>/`` with the
   recording, ``clips/*.wav`` and ``style.json``.
2. **Speak** (``render``): plain text goes through the director (punctuation,
   an emotion per sentence). Each line is rendered with the style's clip of
   that emotion as the reference *and its transcript*, on an engine that
   continues its prompt (``COPIES_DELIVERY``), so the line is spoken the way
   the clip was. A line that comes out faster or slower than its clip is
   time-stretched to the clip's pace (pitch kept), and the lines are joined
   with the speaker's own measured pauses.

Clips are cut where the speaker paused, so none starts or ends mid-word.
"""

from __future__ import annotations

import io
import json
import os
import re
import secrets
import shutil
import statistics
import subprocess
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

from lingo.core import paths

STYLE_ID = re.compile(r"^sty_[0-9a-f]{8}$")
CLIP_ID = re.compile(r"^c\d{2,3}$")
MIN_REFERENCE_S, MAX_REFERENCE_S = 8.0, 900.0
MAX_UPLOAD_BYTES = 300 * 1024 * 1024
#: A clip is closed once it reaches TARGET; never longer than MAX (IndicF5 reads 15 s).
CLIP_MIN_S, CLIP_TARGET_S, CLIP_MAX_S = 3.5, 8.0, 12.0
#: A silence this long ends a clip even when it is short (a change of thought).
CLIP_BREAK_S = 1.2
#: Engines that continue their prompt: given a clip and its transcript, they
#: speak the new text the way the clip was spoken. Others only copy timbre.
COPIES_DELIVERY = frozenset({"indicf5", "voxcpm2", "cosyvoice", "moss-tts-v15"})
DEFAULT_ENGINE = "indicf5"
#: Below this the reference is band-limited, and so is every take cloned from it.
LOW_SAMPLE_RATE = 24_000
#: A line within this much of its clip's pace is left alone; beyond, brought
#: towards it, at most by these factors (more sounds processed).
PACE_TOLERANCE = 0.06
TEMPO_MIN, TEMPO_MAX = 0.75, 1.33
#: Engines that honour ``/generate``'s ``speed``: an off-pace line is spoken
#: again at the right speed (natural), and only what remains is time-stretched.
SPEED_ENGINES = frozenset({"indicf5"})
#: The nearest emotion to use when the reference has no clip of the line's own.
NEAREST = {
    "praising": ("excited", "encouraging"),
    "excited": ("praising", "encouraging"),
    "encouraging": ("praising", "excited", "explaining"),
    "questioning": ("explaining", "neutral"),
    "serious": ("explaining", "neutral"),
    "empathetic": ("serious", "explaining", "neutral"),
    "explaining": ("neutral",),
    "neutral": ("explaining",),
}
#: Ranges a measured pause is held to (ms), and what a pause kind falls back to.
PAUSE_LIMITS = {"clause": (120, 700), "sentence": (200, 1500), "paragraph": (400, 2500)}
_FRAME_S = 0.02
_TERMINAL = re.compile(r"[.?!।॥…]\s*$")


class InvalidStyle(ValueError):
    pass


class StyleNotFound(LookupError):
    pass


# ── Measuring speech ────────────────────────────────────────────────────────

def _frame_db(audio, rate: int):
    import numpy as np

    hop = max(1, int(rate * _FRAME_S))
    count = len(audio) // hop
    if count == 0:
        return np.zeros(0)
    frames = np.asarray(audio[: count * hop], dtype=np.float64).reshape(count, hop)
    return 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)


def speech_mask(audio, rate: int, *, bridge_s: float = 0.15):
    """Per 20 ms frame: is it speech? Gaps shorter than ``bridge_s`` count as speech."""
    import numpy as np

    db = _frame_db(audio, rate)
    if db.size == 0:
        return np.zeros(0, dtype=bool)
    floor, peak = np.percentile(db, 10), np.percentile(db, 99)
    if peak - floor < 12:  # no clear speech/silence contrast: all speech
        return np.ones(db.size, dtype=bool)
    # Relative to the floor, but never within 32 dB of the loudest speech: an
    # engine's digital-silence pauses pull the floor far below the room tone
    # that fills the pauses between joined lines.
    mask = db > max(floor + 0.3 * (peak - floor), peak - 32)
    bridge = int(round(bridge_s / _FRAME_S))
    on = np.flatnonzero(mask)
    for a, b in zip(on[:-1], on[1:]):
        if 1 < b - a <= bridge + 1:
            mask[a:b] = True
    return mask


def speech_seconds(audio, rate: int) -> float:
    return float(speech_mask(audio, rate).sum()) * _FRAME_S


def silences(audio, rate: int, *, min_s: float = 0.15) -> list[tuple[float, float]]:
    """Silences of at least ``min_s`` between the first and last speech."""
    import numpy as np

    mask = speech_mask(audio, rate)
    on = np.flatnonzero(mask)
    found = []
    for a, b in zip(on[:-1], on[1:]):
        if (b - a - 1) * _FRAME_S >= min_s:
            found.append(((a + 1) * _FRAME_S, b * _FRAME_S))
    return found


_DEVANAGARI_WORD = re.compile("[\u0900-\u097f]+")
_LATIN_WORD = re.compile(r"[A-Za-z]+")
_LATIN_NUCLEUS = re.compile(r"[aeiouy]+", re.I)


def _is_consonant(ch: str) -> bool:
    return "\u0915" <= ch <= "\u0939" or "\u0958" <= ch <= "\u095f"


def _hindi_syllables(word: str) -> int:
    """Syllables of one Devanagari word as spoken: with Hindi's schwa deletion.

    Every akshara carries a vowel, but the inherent "a" is silent at the end of
    a word (अब: "ab") and between a vowel and a consonant-vowel (अगला: "ag-la"),
    so counting aksharas would make Hindi look far faster than English.
    """
    schwa: list[bool] = []  # per akshara: does it carry only the inherent "a"?
    joined = False  # the last consonant had a virama: the next one joins its akshara
    for ch in word:
        if _is_consonant(ch):
            if joined and schwa:
                schwa[-1] = True
            else:
                schwa.append(True)
            joined = False
        elif ch == "\u094d":  # virama
            joined = True
        elif "\u093e" <= ch <= "\u094c" or ch in "\u0962\u0963":  # vowel signs
            if schwa:
                schwa[-1] = False
            joined = False
        elif "\u0904" <= ch <= "\u0914" or ch in "\u0960\u0961":  # independent vowels
            schwa.append(False)
            joined = False
    if joined and schwa:  # a word ending in a virama: its last consonant has no vowel
        schwa.pop()
    voiced = [True] * len(schwa)
    if len(schwa) > 1 and schwa[-1]:
        voiced[-1] = False
    for i in range(len(schwa) - 2, 0, -1):
        if schwa[i] and voiced[i + 1] and voiced[i - 1]:
            voiced[i] = False
    return sum(voiced)


def syllables(text: str) -> int:
    """About how many syllables ``text`` has as spoken, in either script.

    Devanagari words follow Hindi's schwa deletion; English words in Latin
    script count their vowel groups. Both count the same word alike (कमांड and
    "command" are two), so a Hinglish clip and a line converted to Devanagari
    for an engine are measured on one scale.
    """
    count = sum(_hindi_syllables(w) for w in _DEVANAGARI_WORD.findall(text))
    for word in _LATIN_WORD.findall(text):
        nuclei = len(_LATIN_NUCLEUS.findall(word))
        if word.lower().endswith("e") and nuclei > 1 and not word.lower().endswith(("le", "ee")):
            nuclei -= 1  # a silent final e
        count += max(1, nuclei)
    return count


def pace(text: str, audio, rate: int) -> float | None:
    """Syllables a second of speech, or None when there is too little to tell."""
    spoken = speech_seconds(audio, rate)
    count = syllables(text)
    if spoken < 0.4 or count < 2:
        return None
    return count / spoken


# ── Analysing a reference ───────────────────────────────────────────────────

@dataclass
class Segment:
    start: float
    end: float
    text: str


def segments_from(transcript: dict) -> list[Segment]:
    found = []
    for item in transcript.get("segments") or []:
        text = (item.get("text") or "").strip()
        try:
            start, end = float(item["start"]), float(item["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if text and end > start:
            found.append(Segment(start, end, text))
    return found


def _boundary(after: Segment, before: Segment | None, gaps: list[tuple[float, float]], total: float) -> float:
    """Where to cut after ``after``: in the middle of the silence that follows it."""
    if before is None:
        return min(total, after.end + 0.15)
    for start, end in gaps:
        if start - 0.3 <= after.end <= end + 0.3 and start < before.start + 0.3:
            return (start + end) / 2
    return (after.end + before.start) / 2


def plan_clips(segments: list[Segment], gaps: list[tuple[float, float]], total: float) -> list[dict]:
    """Consecutive segments grouped into clips, each cut in the silence around it."""
    clips: list[dict] = []
    group: list[Segment] = []

    def close(next_segment: Segment | None):
        start = group[0].start
        previous = clips[-1]["end"] if clips else 0.0
        start = max(previous, start - 0.12)
        end = _boundary(group[-1], next_segment, gaps, total)
        clips.append({"start": round(start, 3), "end": round(end, 3),
                      "text": " ".join(s.text for s in group),
                      "ends_sentence": bool(_TERMINAL.search(group[-1].text))})

    for index, segment in enumerate(segments):
        if group:
            span = segment.end - group[0].start
            gap = segment.start - group[-1].end
            if span > CLIP_MAX_S or gap >= CLIP_BREAK_S or group[-1].end - group[0].start >= CLIP_TARGET_S:
                close(segment)
                group = []
        group.append(segment)
    if group:
        close(None)
    usable = [c for c in clips if CLIP_MIN_S <= c["end"] - c["start"] <= CLIP_MAX_S + 1.0]
    if not usable and clips:  # a short reference: keep its best clip anyway
        usable = [max(clips, key=lambda c: min(c["end"] - c["start"], CLIP_MAX_S))]
    for number, clip in enumerate(usable, 1):
        clip["id"] = f"c{number:02d}"
    return usable


def pause_profile(segments: list[Segment], gaps: list[tuple[float, float]]) -> dict:
    """The speaker's pauses (ms): between sentences, inside one, and the longer breaks.

    A silence where one recognised segment ends and the next begins is a pause
    between sentences (recognisers break at the speaker's breath groups, often
    without a full stop); a silence inside a segment is a clause pause.
    """
    from lingo.tts import director

    ends = [s.end for s in segments[:-1]]
    sentence, clause = [], []
    for start, end in gaps:
        length = (end - start) * 1000
        if any(start - 0.3 <= e <= end + 0.3 for e in ends):
            sentence.append(length)
        else:
            clause.append(length)

    def held(kind: str, value: float) -> int:
        low, high = PAUSE_LIMITS[kind]
        return int(round(min(high, max(low, value))))

    found = {"samples": {"sentence": len(sentence), "clause": len(clause)}}
    found["sentence_ms"] = held("sentence", statistics.median(sentence)) if len(sentence) >= 2 \
        else director.PAUSES["sentence"]
    found["clause_ms"] = held("clause", statistics.median(clause)) if len(clause) >= 2 else 200
    longer = sorted(sentence)[int(len(sentence) * 0.8)] if len(sentence) >= 4 else 0
    found["paragraph_ms"] = held("paragraph", min(found["sentence_ms"] * 3,
                                                  max(longer, found["sentence_ms"] * 1.8)))
    found["topic_ms"] = held("paragraph", found["paragraph_ms"] * 1.3)
    return found


def label(clips: list[dict], llm) -> None:
    """Each clip's emotion: what most of its words say (the director's model)."""
    from lingo.tts import director

    for clip in clips:
        weight: dict[tuple[str, int], int] = {}
        for paragraph in director.direct(clip["text"], llm, strict=True):
            for sentence in paragraph.sentences:
                key = (sentence.emotion, sentence.intensity)
                weight[key] = weight.get(key, 0) + len(sentence.text)
        emotion, intensity = max(weight, key=weight.get) if weight else (director.DEFAULT_EMOTION, 2)
        clip["emotion"], clip["intensity"] = emotion, intensity


def choose(clips: list[dict]) -> tuple[dict[str, str], str]:
    """One clip per emotion found (the most typical of its pace), and the anchor clip.

    Using the same clip for every line of an emotion keeps the voice steady.
    """
    paces = [c["pace"] for c in clips if c.get("pace")]
    middle = statistics.median(paces) if paces else 0.0

    def typical(clip: dict) -> tuple:
        off = abs((clip.get("pace") or middle) - middle)
        return (off, abs((clip["end"] - clip["start"]) - CLIP_TARGET_S))

    by_emotion: dict[str, str] = {}
    for emotion in sorted({c["emotion"] for c in clips}):
        by_emotion[emotion] = min((c for c in clips if c["emotion"] == emotion), key=typical)["id"]
    calm = [c for c in clips if c["emotion"] in ("neutral", "explaining")] or clips
    return by_emotion, min(calm, key=typical)["id"]


def clip_for(style: dict, emotion: str) -> dict:
    """The clip a line of ``emotion`` is spoken from."""
    clips = {c["id"]: c for c in style["clips"]}
    for candidate in (emotion, *NEAREST.get(emotion, ())):
        if candidate in style["by_emotion"]:
            return clips[style["by_emotion"][candidate]]
    return clips[style["anchor"]]


def analyse(audio, rate: int, transcript: dict, llm, *, name: str, source_rate: int) -> dict:
    """The style for a reference recording (no files written; see ``save``)."""
    import numpy as np

    total = len(audio) / rate
    segments = segments_from(transcript)
    if not segments:
        raise InvalidStyle("No speech was recognised in the reference recording.")
    gaps = silences(audio, rate)
    clips = plan_clips(segments, gaps, total)
    if not clips:
        raise InvalidStyle("The reference has no stretch of speech long enough to clone from.")
    for clip in clips:
        piece = audio[int(clip["start"] * rate): int(clip["end"] * rate)]
        clip["duration_s"] = round(len(piece) / rate, 2)
        found = pace(clip["text"], piece, rate)
        clip["pace"] = round(found, 2) if found else None
    label(clips, llm)
    by_emotion, anchor = choose(clips)
    paces = [c["pace"] for c in clips if c["pace"]]
    warnings = []
    if source_rate < LOW_SAMPLE_RATE:
        warnings.append({"code": "low_sample_rate", "sample_rate": source_rate,
                         "message": f"The recording is {source_rate / 1000:g} kHz, so every take will sound "
                                    "muffled like it. Record at 44.1 or 48 kHz for clear takes."})
    missing = sorted(set(NEAREST) - set(by_emotion))
    if missing:
        warnings.append({"code": "emotions_missing", "emotions": missing,
                         "message": "The reference has no clip of these emotions; lines with them use the "
                                    "nearest one it has. Add a recording that speaks them for a closer match."})
    peak = float(np.abs(audio).max()) if len(audio) else 0.0
    if peak >= 0.999:
        warnings.append({"code": "clipped", "message": "The recording is clipped (too loud); takes copy "
                                                       "that distortion."})
    return {
        "version": 1, "name": name, "duration_s": round(total, 2), "sample_rate": rate,
        "source_sample_rate": source_rate, "language": transcript.get("language"),
        "pace": round(statistics.median(paces), 2) if paces else None,
        "pauses": pause_profile(segments, gaps),
        "clips": clips, "by_emotion": by_emotion, "anchor": anchor, "warnings": warnings,
    }


# ── Storing styles ──────────────────────────────────────────────────────────

def styles_dir() -> Path:
    return paths.data_dir() / "styles"


def style_dir(style_id: str) -> Path:
    if not STYLE_ID.fullmatch(style_id or ""):
        raise InvalidStyle("Invalid style id.")
    return styles_dir() / style_id


def new_id() -> str:
    return f"sty_{secrets.token_hex(4)}"


def save(style_id: str, style: dict, audio, rate: int) -> dict:
    """Write the reference, its clips and ``style.json``; returns the stored style."""
    import soundfile as sf

    folder = style_dir(style_id)
    work = folder.with_name(folder.name + ".part")
    shutil.rmtree(work, ignore_errors=True)
    (work / "clips").mkdir(parents=True)
    sf.write(work / "reference.wav", audio, rate, subtype="PCM_24")
    for clip in style["clips"]:
        piece = audio[int(clip["start"] * rate): int(clip["end"] * rate)]
        sf.write(work / "clips" / f"{clip['id']}.wav", piece, rate, subtype="PCM_24")
    stored = {"id": style_id, **style}
    (work / "style.json").write_text(json.dumps(stored, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.rmtree(folder, ignore_errors=True)
    os.replace(work, folder)
    return stored


def load(style_id: str) -> dict:
    target = style_dir(style_id) / "style.json"
    if not target.is_file():
        raise StyleNotFound(f"There is no style {style_id}.")
    return json.loads(target.read_text(encoding="utf-8"))


def listing() -> list[dict]:
    root = styles_dir()
    found = []
    for folder in sorted(root.glob("sty_*")) if root.is_dir() else []:
        if STYLE_ID.fullmatch(folder.name) and (folder / "style.json").is_file():
            style = load(folder.name)
            found.append(summary(style))
    return found


def summary(style: dict) -> dict:
    return {key: style.get(key) for key in ("id", "name", "duration_s", "source_sample_rate", "pace",
                                            "pauses", "by_emotion", "anchor", "warnings")} | {
        "clips": [{k: c.get(k) for k in ("id", "start", "end", "duration_s", "text", "emotion",
                                         "intensity", "pace")} for c in style["clips"]]}


def clip_path(style_id: str, clip_id: str) -> Path:
    if not CLIP_ID.fullmatch(clip_id or ""):
        raise InvalidStyle("Invalid clip id.")
    return style_dir(style_id) / "clips" / f"{clip_id}.wav"


def delete(style_id: str) -> bool:
    folder = style_dir(style_id)
    if not folder.is_dir():
        return False
    shutil.rmtree(folder)
    return True


def decode(source: Path, ffmpeg: str | None) -> tuple:
    """Mono float32 audio of any recording (video too), at its own rate up to 48 kHz.

    Returns ``(audio, rate, source_rate)``.
    """
    import numpy as np
    import soundfile as sf

    try:
        data, rate = sf.read(source, dtype="float32", always_2d=True)
        audio, source_rate = data.mean(axis=1), rate
    except Exception:  # noqa: BLE001 — not a format soundfile reads: decode with ffmpeg
        if not ffmpeg:
            raise InvalidStyle("This recording needs ffmpeg to read. Install it from Settings → Audio tools, "
                               "or send a WAV or FLAC file.") from None
        probe = subprocess.run([ffmpeg, "-hide_banner", "-i", str(source)], capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
        found = re.search(r"Audio:.*?(\d{4,6}) Hz", probe.stderr)
        source_rate = int(found.group(1)) if found else 48_000
        rate = min(source_rate, 48_000)
        result = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(source), "-vn",
                                 "-ac", "1", "-ar", str(rate), "-f", "f32le", "pipe:1"], capture_output=True)
        if result.returncode != 0 or not result.stdout:
            raise InvalidStyle("The recording can't be read as audio.") from None
        audio = np.frombuffer(result.stdout, dtype=np.float32).copy()
    if rate > 48_000:
        import torch
        import torchaudio.functional as F

        audio = F.resample(torch.from_numpy(np.ascontiguousarray(audio)), rate, 48_000).numpy()
        rate = 48_000
    seconds = len(audio) / rate
    if not MIN_REFERENCE_S <= seconds <= MAX_REFERENCE_S:
        raise InvalidStyle(f"The reference must be {MIN_REFERENCE_S:g} seconds to {MAX_REFERENCE_S / 60:g} "
                           f"minutes long (got {seconds:.1f} s).")
    return np.ascontiguousarray(audio, dtype=np.float32), rate, source_rate


# ── Speaking in a style ─────────────────────────────────────────────────────

#: (form fields, uploads {field: (filename, bytes, content type)}) -> (WAV bytes, headers).
Synthesize = Callable[[dict, dict], Awaitable[tuple[bytes, dict]]]
#: (mono audio, rate, tempo) -> stretched audio; tempo > 1 speeds up.
Stretch = Callable[[object, int, float], Awaitable[object]]


@dataclass
class Spoken:
    audio: object
    rate: int
    text: str
    seed: int
    lines: list[dict] = field(default_factory=list)  # per line: clip, pace, tempo


def pause_kind(pause_ms: int | None) -> str:
    """The director's pause kind behind a line's ``pause_after_ms``."""
    from lingo.tts import director

    for kind, value in director.PAUSES.items():
        if value == pause_ms:
            return kind
    return "sentence"


def style_pause(style: dict, pause_ms: int | None) -> int:
    kind = pause_kind(pause_ms)
    if kind == "end":
        return 0
    return int(style["pauses"][f"{kind}_ms"])


def tempo_for(clip_pace: float | None, line_pace: float | None) -> float:
    """The stretch that brings a line to its clip's pace (1.0: leave it)."""
    if not clip_pace or not line_pace:
        return 1.0
    tempo = clip_pace / line_pace
    if abs(tempo - 1) <= PACE_TOLERANCE:
        return 1.0
    return round(min(TEMPO_MAX, max(TEMPO_MIN, tempo)), 3)


async def render(style: dict, document: dict, *, engine: str, language: str | None, seed: int,
                 synthesize: Synthesize, match_pace: bool = True, stretch: Stretch | None = None,
                 stop: Callable[[], Awaitable[bool]] | None = None,
                 take_ids: list[str] | None = None) -> Spoken:
    """Every directed line from its emotion's clip, at the clip's pace, joined with the style's pauses.

    With ``match_pace``, a line off its clip's pace is spoken again at the
    right ``speed`` on an engine that honours it (``SPEED_ENGINES``); what is
    still off is time-stretched with ``stretch`` (none: left as it is).
    """
    import numpy as np
    import soundfile as sf

    from lingo.tts import assemble, hinglish
    from lingo.tts.speak import RenderFailed, RenderStopped, spoken_text

    take_ids = [] if take_ids is None else take_ids
    folder = style_dir(style["id"])
    voices, rate, report = [], None, []
    for line in document["lines"]:
        if stop is not None and await stop():
            raise RenderStopped("The take was cancelled.")
        clip = clip_for(style, line["emotion"])
        text, ref_text = line["text"], clip["text"]
        if engine in hinglish.ENGINES:  # this engine reads only Indian scripts
            text, _ = hinglish.convert(text)
            ref_text, _ = hinglish.convert(ref_text)
        form = {"text": text, "ref_text": ref_text, "engine": engine, "seed": str(seed)}
        if language:
            form["language"] = language
        clip_bytes = (folder / "clips" / f"{clip['id']}.wav").read_bytes()
        uploads = {"ref_audio": (f"{clip['id']}.wav", clip_bytes, "audio/wav")}

        async def take(fields: dict):
            audio, headers = await synthesize(fields, uploads)
            headers = {k.lower(): v for k, v in headers.items()}
            if headers.get("x-audio-id"):
                take_ids.append(headers["x-audio-id"])
            samples, sr = sf.read(io.BytesIO(audio), dtype="float32", always_2d=True)
            return np.ascontiguousarray(samples.mean(axis=1)), sr

        mono, sr = await take(form)
        if rate is None:
            rate = sr
        elif sr != rate:
            raise RenderFailed(f"Line {line['id']} came back at {sr} Hz, the others at {rate} Hz.")
        first_pace = line_pace = pace(text, mono, sr)
        speed = tempo = 1.0
        if match_pace:
            speed = tempo_for(clip.get("pace"), line_pace)
            if speed != 1.0 and engine in SPEED_ENGINES:
                again, again_rate = await take({**form, "speed": str(speed)})
                if again_rate == rate:
                    mono, line_pace = again, pace(text, again, sr)
            else:
                speed = 1.0
            tempo = tempo_for(clip.get("pace"), line_pace) if stretch is not None else 1.0
            if tempo != 1.0:
                mono = np.ascontiguousarray(await stretch(mono, sr, tempo), dtype=np.float32)
        voices.append(mono)
        report.append({"id": line["id"], "clip": clip["id"], "emotion": line["emotion"],
                       "clip_pace": clip.get("pace"), "line_pace": round(first_pace, 2) if first_pace else None,
                       "speed": speed, "tempo": tempo})
    pauses = [style_pause(style, line.get("pause_after_ms")) for line in document["lines"]]
    for entry, pause in zip(report, pauses):
        entry["pause_after_ms"] = pause
    joined, _, _ = assemble.join(voices, rate, pauses)
    return Spoken(audio=joined.astype(np.float32), rate=rate, text=spoken_text(document), seed=seed,
                  lines=report)


def ffmpeg_stretch(ffmpeg: str) -> Stretch:
    """A pitch-keeping time stretch with ffmpeg's atempo."""
    import asyncio

    import numpy as np

    from services.ffmpeg_utils import _atempo_chain

    async def stretch(audio, rate: int, tempo: float):
        def run():
            result = subprocess.run(
                [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "f32le", "-ar", str(rate), "-ac", "1",
                 "-i", "pipe:0", "-af", _atempo_chain(tempo), "-f", "f32le", "-ar", str(rate), "-ac", "1",
                 "pipe:1"],
                input=np.ascontiguousarray(audio, dtype=np.float32).tobytes(), capture_output=True)
            if result.returncode != 0 or not result.stdout:
                return audio  # an unstretched line beats a failed take
            return np.frombuffer(result.stdout, dtype=np.float32).copy()

        return await asyncio.to_thread(run)

    return stretch
