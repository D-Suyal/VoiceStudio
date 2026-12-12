"""Scoring a take: did it say the text, in the teacher's voice, cleanly?

Runs in the backend process. The models load on first use and stay loaded
until ``release()``; every model is local (installed revisions only) and goes
through the app's licence gate first:

* ``Systran/faster-whisper-large-v3`` (MIT): the transcript, compared with
  the text by ``lingo.eval.text.error_rate``;
* ``pyannote/wespeaker-voxceleb-resnet34-LM`` (CC BY 4.0, credited in
  docs/lingo/voice-training.md): speaker embeddings, compared by cosine;
* DNSMOS P.835 (``lingo.eval.dnsmos``).

``score`` also runs the model-free checks in ``lingo.eval.signal`` and marks a
take ``sane: false`` when it fails one of the hard limits below. Those catch
the failures listeners notice first: skipped or repeated words, speech that
never stops, long silences and clipping.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lingo.eval import dnsmos, signal, text

WHISPER_REPO = "Systran/faster-whisper-large-v3"
SPEAKER_REPO = "pyannote/wespeaker-voxceleb-resnet34-LM"
LANGUAGE = "hi"
#: The one file used from a repository that is loaded file by file. Its other
#: files (README, .gitattributes) may be absent: other app features fetch only
#: the weights, and a whole-snapshot check would call such a copy missing.
FILES = {SPEAKER_REPO: "pytorch_model.bin"}

#: Hard limits: a take beyond any of these is not usable.
MAX_ERROR_RATE = 0.35
MAX_LEAD_S = 1.0
MAX_TRAIL_S = 1.0
MAX_CLIPPED = 0.001
#: Speaking rate limits, in skeleton consonants per second of speech.
MIN_RATE, MAX_RATE = 2.5, 25.0
#: Second opinions for a take whose transcript lost whole phrases. Whisper told
#: to transcribe Hindi drops an English phrase ("Never delete a file, ये बात …"
#: comes back as only the Hindi), so such a take is transcribed again with the
#: language detected, then as English, and the closest transcript counts.
RETRY_LANGUAGES: tuple[str | None, ...] = (None, "en")
#: Only a transcript this much shorter than the text counts as "lost phrases".
#: A garbled word keeps the length, and a second opinion in another script
#: could let it pass, so garbled takes get no retry.
DROPPED_SHARE = 0.75
#: Whisper writes clock times with a dot ("4.30 बजे"); the text says "4:30 बजे".
# (No \b after बजे: its final vowel sign is not a word character.)
_CLOCK = re.compile(r"\b(\d{1,2})\.(\d{2})(?=\s*(?:बजे|baje))")

Normalize = Callable[[str, str], str]


class ScorerUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Voice:
    """What the takes of one voice are compared with."""

    embedding: np.ndarray | None = None
    prosody: dict | None = None  # emotion -> signal.prosody_targets() entry


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom else 0.0


def centroid(embeddings: list[np.ndarray]) -> np.ndarray:
    """Mean of unit-length embeddings, itself unit length."""
    stacked = np.stack([e / max(np.linalg.norm(e), 1e-12) for e in embeddings])
    mean = stacked.mean(axis=0)
    return (mean / max(np.linalg.norm(mean), 1e-12)).astype(np.float32)


class Scorers:
    def __init__(self, normalize: Normalize | None = None, beam_size: int = 5):
        self._lock = threading.RLock()
        self._whisper = None
        self._speaker = None
        self._normalize = normalize
        self.beam_size = beam_size

    # ---- models -------------------------------------------------------
    def _local(self, repo: str, filename: str | None = None) -> str:
        from huggingface_hub import hf_hub_download, snapshot_download
        from huggingface_hub.constants import HF_HUB_CACHE
        from services.hf_revisions import installed_revision
        from services.model_acceptance import ensure_accepted

        ensure_accepted([repo])
        revision = installed_revision(repo, HF_HUB_CACHE)
        try:
            if filename:
                return hf_hub_download(repo, filename, revision=revision, local_files_only=True)
            return snapshot_download(repo, revision=revision, local_files_only=True)
        except Exception as exc:  # noqa: BLE001 — any miss means "not downloaded"
            raise ScorerUnavailable(f"{repo} isn't downloaded. Install Lingo's quality checks first.") from exc

    def whisper(self):
        with self._lock:
            if self._whisper is None:
                from core.cudnn8 import ctranslate2_cudnn_status
                from core.windows_rocm.ct2 import prepare_import

                prepare_import()
                from faster_whisper import WhisperModel

                source = self._local(WHISPER_REPO)
                import torch

                if torch.cuda.is_available() and ctranslate2_cudnn_status()[0]:
                    self._whisper = WhisperModel(source, device="cuda", compute_type="int8_float16")
                else:
                    self._whisper = WhisperModel(source, device="cpu", compute_type="int8")
            return self._whisper

    def speaker_model(self):
        with self._lock:
            if self._speaker is None:
                checkpoint = self._local(SPEAKER_REPO, FILES[SPEAKER_REPO])
                from core.windows_rocm.pipelines import prepare_audio_imports
                from services.asr_backend import WhisperXBackend

                # pyannote checkpoints need the app's safe-unpickling allowlist (#270).
                WhisperXBackend._allow_vad_pickle_globals()
                prepare_audio_imports()
                import torch
                from pyannote.audio import Inference, Model

                model = Model.from_pretrained(checkpoint)
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                self._speaker = Inference(model, window="whole", device=device)
            return self._speaker

    def release(self) -> None:
        with self._lock:
            self._whisper = None
            self._speaker = None
        dnsmos.unload()
        try:
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    # ---- measurements -------------------------------------------------
    def transcribe(self, audio: np.ndarray, language: str | None = LANGUAGE) -> str:
        """``language`` None lets Whisper detect it."""
        with self._lock:
            segments, _ = self.whisper().transcribe(
                audio, language=language, beam_size=self.beam_size, vad_filter=False,
                condition_on_previous_text=False, without_timestamps=True,
            )
            return "".join(s.text for s in segments).strip()

    def embed(self, audio: np.ndarray) -> np.ndarray:
        import torch

        with self._lock:
            waveform = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))[None]
            vector = self.speaker_model()({"waveform": waveform, "sample_rate": signal.RATE})
        return np.asarray(vector, dtype=np.float32).ravel()

    def _hypothesis(self, transcript: str) -> str:
        hypothesis = _CLOCK.sub(r"\1:\2", transcript)
        return self._normalize(hypothesis, LANGUAGE) if self._normalize else hypothesis

    def error_rate(self, spoken: str, transcript: str) -> float:
        return round(text.error_rate(spoken, self._hypothesis(transcript)), 4)

    def _lost_phrases(self, spoken: str, transcript: str) -> bool:
        heard = len(text.skeleton(self._hypothesis(transcript)))
        return heard < DROPPED_SHARE * len(text.skeleton(spoken))

    def score(self, path: Path | str, spoken: str, *, emotion: str | None = None,
              voice: Voice | None = None, quality: bool = True) -> dict:
        """Every measurement of one take, and whether it is ``sane``."""
        audio = signal.load(path)
        result: dict = {"duration_s": round(len(audio) / signal.RATE, 3), "problems": []}
        bounds = signal.speech_bounds(audio)
        if bounds is None:
            result.update(sane=False, cer=1.0, transcript="", problems=["silent"])
            return result
        start, end = bounds
        result["lead_s"] = round(start, 3)
        result["trail_s"] = round(result["duration_s"] - end, 3)
        result["clipped"] = round(signal.clipped_fraction(audio), 5)
        result["transcript"] = self.transcribe(audio)
        result["cer"] = self.error_rate(spoken, result["transcript"])
        retry = result["cer"] > MAX_ERROR_RATE and self._lost_phrases(spoken, result["transcript"])
        for language in RETRY_LANGUAGES if retry else ():
            transcript = self.transcribe(audio, language)
            cer = self.error_rate(spoken, transcript)
            if cer < result["cer"]:
                result.update(transcript=transcript, cer=cer, transcript_language=language or "auto")
            if cer <= MAX_ERROR_RATE:
                break
        consonants = len(text.skeleton(spoken))
        rate = consonants / max(end - start, 1e-3)
        result["rate_cps"] = round(rate, 2)
        if voice is not None and voice.embedding is not None:
            result["sim"] = round(_cosine(self.embed(audio), voice.embedding), 4)
        if quality:
            result["dnsmos"] = dnsmos.score(audio)
        result["prosody"] = signal.prosody(audio)
        targets = (voice.prosody or {}) if voice is not None else {}
        match = signal.prosody_match(result["prosody"], targets.get(emotion) if emotion else None)
        if match is not None:
            result["prosody_match"] = match
        problems = result["problems"]
        if result["cer"] > MAX_ERROR_RATE:
            problems.append("words")
        if result["lead_s"] > MAX_LEAD_S:
            problems.append("leading_silence")
        if result["trail_s"] > MAX_TRAIL_S:
            problems.append("trailing_silence")
        if result["clipped"] > MAX_CLIPPED:
            problems.append("clipping")
        if consonants >= 5 and not MIN_RATE <= rate <= MAX_RATE:
            problems.append("too_slow" if rate < MIN_RATE else "too_fast")
        result["sane"] = not problems
        return result


_shared: Scorers | None = None
_shared_lock = threading.Lock()


def get(normalize: Normalize | None = None) -> Scorers:
    """The process-wide scorers (one copy of each model)."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = Scorers(normalize)
        elif normalize is not None and _shared._normalize is None:
            _shared._normalize = normalize
        return _shared


def release() -> None:
    with _shared_lock:
        if _shared is not None:
            _shared.release()


def _present(repo: str) -> bool:
    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE
    from services.hf_revisions import installed_revision

    revision = installed_revision(repo, HF_HUB_CACHE)
    try:
        if repo in FILES:
            hf_hub_download(repo, FILES[repo], revision=revision, local_files_only=True)
        else:
            snapshot_download(repo, revision=revision, local_files_only=True)
        return True
    except Exception:  # noqa: BLE001 — any miss means "not downloaded"
        return False


def status() -> dict:
    """Which quality-check models are present, without loading any."""
    found = {"whisper": _present(WHISPER_REPO), "speaker": _present(SPEAKER_REPO), "dnsmos": dnsmos.installed()}
    return {**found, "ready": all(found.values())}


def install(progress: Callable[[str], None] | None = None) -> dict:
    """Download every missing quality-check model at its reviewed revision."""
    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE
    from services.hf_revisions import remember_revision, revision_for
    from services.model_acceptance import ensure_accepted

    for repo in (WHISPER_REPO, SPEAKER_REPO):
        if _present(repo):
            continue
        ensure_accepted([repo])
        if progress:
            progress(repo)
        revision = revision_for(repo)
        if repo in FILES:
            hf_hub_download(repo, FILES[repo], revision=revision, cache_dir=HF_HUB_CACHE)
        else:
            snapshot_download(repo, revision=revision, cache_dir=HF_HUB_CACHE)
        remember_revision(repo, revision, HF_HUB_CACHE)
    if not dnsmos.installed():
        if progress:
            progress("DNSMOS")
        dnsmos.install()
    return status()
