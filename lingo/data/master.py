"""Master audio (plan Track 4.3): ``derived/audio.wav`` and the sentence clips.

``derived/audio.wav`` is the microphone recording as 48 kHz, 24-bit mono. It
is not trimmed: every time in the take's derived files is measured from its
first sample, which is also the microphone's, so the sync offsets apply as
they are. ``derived/segments/<line>.wav`` (one per transcript sentence, for
voice training) are cut from it once the transcript has timings, with a short
margin that never reaches into the next sentence.
"""

from __future__ import annotations

import json
from pathlib import Path

from lingo.data import media

RATE = 48_000
MARGIN_S = 0.05


def write_audio(source: Path, target: Path) -> float:
    """Convert the microphone file to the master; returns its length in seconds."""
    import soundfile as sf

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".part.wav")
    done = media._run(["-y", "-i", str(source), "-vn", "-ac", "1", "-ar", str(RATE),
                       "-c:a", "pcm_s24le", str(temporary)])
    if done.returncode != 0:
        tail = done.stderr.decode("utf-8", "replace").strip().splitlines()[-2:]
        raise media.MediaError(f"{source.name}: can't be converted ({' | '.join(tail)}).")
    temporary.replace(target)
    return float(sf.info(str(target)).duration)


def write_segments(audio_path: Path, transcript_path: Path, folder: Path) -> list[str]:
    """One WAV per transcript sentence; returns the line ids written."""
    import soundfile as sf

    audio, rate = sf.read(str(audio_path), dtype="float32")
    sentences = sorted(json.loads(transcript_path.read_text(encoding="utf-8"))["sentences"],
                       key=lambda s: s["start"])
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for index, sentence in enumerate(sentences):
        before = sentences[index - 1]["end"] if index else 0.0
        after = sentences[index + 1]["start"] if index + 1 < len(sentences) else len(audio) / rate
        start = max(before, sentence["start"] - MARGIN_S, 0.0)
        end = min(after, sentence["end"] + MARGIN_S, len(audio) / rate)
        sf.write(str(folder / f"{sentence['id']}.wav"), audio[int(start * rate):int(end * rate)], rate,
                 subtype="PCM_24")
        written.append(sentence["id"])
    return written
