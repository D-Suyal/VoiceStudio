"""Track 4.4: word timings by forced alignment, with a stand-in CTC model."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from lingo.data import align
from lingo.data.__main__ import main
from lingo.validate import check, sample
from services.text_normalization import normalize_text

FRAME = 320  # wav2vec2: one frame per 20 ms at 16 kHz
#: A vocabulary like the real model's: blank first, Devanagari characters, the word delimiter.
VOCAB = {"<pad>": 7, "<s>": 1, "</s>": 2, "<unk>": 3, "|": 4}
for code in range(0x0900, 0x0980):
    VOCAB.setdefault(chr(code), len(VOCAB) + 10)
VOCAB.pop("क़", None)  # no precomposed क़: the model only knows क + ़


class FakeCTC:
    """Logits that say token X during its planned frames, blank otherwise."""

    def __init__(self, plan: list[tuple[int, int, int]]):
        self.plan = plan
        self.size = max(VOCAB.values()) + 1

    def parameters(self):
        yield torch.zeros(1)

    def __call__(self, window):
        frames = window.shape[1] // FRAME
        logits = torch.full((frames, self.size), -8.0)
        logits[:, VOCAB["<pad>"]] = 6.0
        for token, start, end in self.plan:
            logits[start:end, :] = -8.0
            logits[start:end, token] = 8.0
        return type("Out", (), {"logits": logits[None]})()


def plan_for(spellings: list[tuple[str, float, float]]) -> list[tuple[int, int, int]]:
    """Each spelled word's characters spread over its (start, end) seconds, a delimiter after it."""
    plan = []
    for spelling, start, end in spellings:
        first, last = round(start / 0.02), round(end / 0.02)
        step = (last - first) / len(spelling)
        for index, char in enumerate(spelling):
            plan.append((VOCAB[char], first + round(index * step), first + round((index + 1) * step)))
        plan.append((VOCAB["|"], last, last + 2))
    return plan


def aligner_for(words: list[tuple[str, float, float]]) -> align.Aligner:
    characters = {c for c in VOCAB if len(c) == 1 and c != "|"}
    spelled = [(align.model_spelling(w, characters), s, e) for w, s, e in words]
    return align.Aligner(model=FakeCTC(plan_for(spelled)), vocabulary=VOCAB)


# ── Text ─────────────────────────────────────────────────────────────────────

def test_words_drop_punctuation_but_keep_apostrophes():
    assert align.words_of("नमस्ते, बच्चों! आज let's code — करें।") == ["नमस्ते", "बच्चों", "आज", "let's", "code", "करें"]


def test_spelling_for_the_model():
    characters = {c for c in VOCAB if len(c) == 1 and c != "|"}
    assert align.model_spelling("class", characters) == "क्लास"
    assert align.model_spelling("class", characters, {"class": ("क्लैस", True)}) == "क्लैस"
    assert align.model_spelling("ज़रूर", characters) == "ज़रूर"
    assert align.model_spelling("क़", characters) == "क़"  # precomposed क़ split for the model
    assert align.model_spelling("123", characters) == ""


# ── Alignment ────────────────────────────────────────────────────────────────

def test_words_are_timed_to_within_a_frame():
    truth = [("आज", 0.40, 0.70), ("हम", 0.80, 1.10), ("class", 1.30, 1.90), ("में", 2.00, 2.30)]
    audio = np.random.default_rng(0).normal(0, 0.1, int(3.0 * 16000)).astype(np.float32)
    words = aligner_for(truth).align(audio, [w for w, _, _ in truth])
    assert [w.word for w in words] == ["आज", "हम", "class", "में"]
    for word, (_, start, end) in zip(words, truth):
        assert abs(word.start - start) <= 0.021 and abs(word.end - end) <= 0.021
        assert word.score > 0.9
    assert words[2].lang == "en" and words[2].as_dict()["lang"] == "en" and "lang" not in words[0].as_dict()


def test_long_audio_is_scored_in_chunks_without_losing_frames(monkeypatch):
    monkeypatch.setattr(align, "CHUNK_S", 1.0)
    monkeypatch.setattr(align, "CONTEXT_S", 0.3)
    aligner = align.Aligner(model=FakeCTC([]), vocabulary=VOCAB)
    audio = np.zeros(int(4.5 * 16000), dtype=np.float32)
    assert abs(aligner.emissions(audio).shape[0] - len(audio) // FRAME) <= 2


def test_unalignable_text_and_too_short_audio_are_refused():
    aligner = align.Aligner(model=FakeCTC([]), vocabulary=VOCAB)
    with pytest.raises(align.AlignError, match="None of the words"):
        aligner.align(np.zeros(16000, dtype=np.float32), ["123"])
    with pytest.raises(align.AlignError, match="too short"):
        aligner.align(np.zeros(320, dtype=np.float32), ["आज", "हम", "सब"])


# ── Takes ────────────────────────────────────────────────────────────────────

def _sample_aligner():
    """Every spoken word of the sample's lines, spread evenly over its line's span."""
    spoken = []
    for line in sample.LINES:
        words = align.words_of(normalize_text(line["text"], "hi"))
        start, end = line["span"]
        step = (end - start) / len(words)
        spoken += [(w, start + i * step + 0.02, start + (i + 1) * step - 0.02) for i, w in enumerate(words)]
    return aligner_for(spoken)


def test_take_transcript_and_clips_pass_validation(tmp_path):
    root = sample.build(tmp_path / "lingo-data")
    take = root / "sessions" / sample.SESSION / "takes" / sample.TAKE
    (take / "derived" / "transcript.json").unlink()
    for clip in (take / "derived" / "segments").glob("*.wav"):
        clip.unlink()
    result = align.align_take(take, root, _sample_aligner(), normalize_text)
    assert result["words"] == 7 and result["mean_score"] > 0.9 and result["doubtful"] == []
    doc = json.loads((take / "derived" / "transcript.json").read_text(encoding="utf-8"))
    first = doc["sentences"][0]
    assert first["id"] == "l01" and first["start"] == pytest.approx(0.22, abs=0.021)
    assert [w["w"] for w in first["words"]] == ["आज", "हम", "loops", "सीखेंगे"] and first["words"][2]["lang"] == "en"
    assert sorted(p.name for p in (take / "derived" / "segments").glob("*.wav")) == ["l01.wav", "l02.wav", "l03.wav"]
    data, _ = check.validate(root, measure=True)
    assert data.report.problems == []


def test_low_confidence_words_fail_the_transcript_check(tmp_path):
    root = sample.build(tmp_path / "lingo-data")
    path = root / "sessions" / sample.SESSION / "takes" / sample.TAKE / "derived" / "transcript.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    for sentence in doc["sentences"]:
        for word in sentence["words"]:
            word["score"] = 0.1
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    data, _ = check.validate(root, measure=True)
    problem = next(p for p in data.report.problems if p.code == "qc.transcript")
    assert "unsure" in problem.message and "l01:आज" in problem.message


def test_command_explains_a_missing_model(monkeypatch, tmp_path, capsys):
    def missing(*_args, **_kwargs):
        raise align.AlignerUnavailable("The word-timing model isn't downloaded.")

    monkeypatch.setattr(align, "Aligner", missing)
    assert main(["align", str(tmp_path)]) == 1
    assert "isn't downloaded" in capsys.readouterr().out
