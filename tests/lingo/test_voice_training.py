"""Voice training (Track 6.1): dataset checks, manifests, the adapter registry,
the training job, and how a trained adapter reaches VoxCPM2."""

from __future__ import annotations

import asyncio
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from lingo.core import paths
from lingo.eval import listening
from lingo.train import dataset, gpu, registry, voxcpm_grpo, voxcpm_lora
from lingo.tts import emotion_refs, runner, script
from services.text_normalization import normalize_text

EMOTIONS = ("neutral", "explaining", "encouraging", "excited", "serious", "questioning", "praising", "empathetic")


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path / "lingo")
    return tmp_path / "lingo"


def _tone(path: Path, seconds: float, rate: int = 24_000, level: float = 0.2) -> None:
    t = np.arange(int(rate * seconds)) / rate
    sf.write(path, level * np.sin(2 * np.pi * 180 * t), rate)


def make_dataset(root: Path, lines: int = 24, seconds: float = 9.0, covers=None) -> Path:
    folder = root / "dataset"
    (folder / "audio").mkdir(parents=True)
    (folder / "consent.pdf").write_bytes(b"%PDF signed")
    speaker = {
        "id": "spk_001", "display_name": "Test Teacher", "languages": ["hi", "en"],
        "consent": {"file": "consent.pdf", "signed": "2026-11-01",
                    "covers": covers or ["voice", "model_training", "commercial_use_of_outputs"]},
    }
    (folder / "speaker.json").write_text(json.dumps(speaker), encoding="utf-8")
    doc = {"id": "scr_8001", "kind": "coverage", "language": "hi-en", "lines": [
        {"id": f"l{i:03d}", "text": f"आज हम {i} नए words सीखेंगे।", "emotion": EMOTIONS[i % 8],
         "intensity": 1 + i % 3}
        for i in range(1, lines + 1)
    ]}
    (folder / "script.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    for line in doc["lines"]:
        _tone(folder / "audio" / f"{line['id']}.wav", seconds)
    return folder


# -- dataset checks ------------------------------------------------------------


def test_a_complete_dataset_passes(tmp_path):
    report = dataset.check(make_dataset(tmp_path))
    assert report.ok, report.errors
    assert len(report.usable) == 24 and round(report.minutes, 1) == 3.6
    assert set(report.minutes_per_emotion()) == set(EMOTIONS)
    assert any("10+" in w for w in report.warnings)  # under the recommended minutes


@pytest.mark.parametrize("covers, expected", [
    (["voice", "commercial_use_of_outputs"], "does not cover model_training"),
    (["model_training", "commercial_use_of_outputs"], "does not cover voice"),
])
def test_consent_must_cover_training_and_commercial_use(tmp_path, covers, expected):
    report = dataset.check(make_dataset(tmp_path, covers=covers))
    assert not report.ok and any(expected in e for e in report.errors)


def test_withdrawn_consent_and_a_missing_form_are_errors(tmp_path):
    folder = make_dataset(tmp_path)
    speaker = json.loads((folder / "speaker.json").read_text(encoding="utf-8"))
    speaker["consent"]["withdrawn"] = "2026-11-20"
    (folder / "speaker.json").write_text(json.dumps(speaker), encoding="utf-8")
    (folder / "consent.pdf").unlink()
    errors = " ".join(dataset.check(folder).errors)
    assert "withdrew consent" in errors and "consent form" in errors


def test_bad_recordings_are_reported_per_line(tmp_path):
    folder = make_dataset(tmp_path, lines=30)
    _tone(folder / "audio" / "l001.wav", 3.0, level=0.0)            # silent
    _tone(folder / "audio" / "l002.wav", 3.0, rate=8_000)           # too low a rate
    _tone(folder / "audio" / "l003.wav", 25.0)                      # too long: skipped
    (folder / "audio" / "l004.wav").unlink()                        # missing: skipped
    (folder / "audio" / "l005.wav").write_bytes(b"not audio")       # unreadable
    _tone(folder / "audio" / "stray.wav", 3.0)                      # not in the script
    report = dataset.check(folder)
    errors, warnings = " ".join(report.errors), " ".join(report.warnings)
    assert "l001: the recording is silent" in errors
    assert "l002: sample rate 8000" in errors
    assert "l005" in errors
    assert "l003: 25.0 s" in warnings and "l004: no recording" in warnings and "stray.wav" in warnings
    assert len(report.usable) == 25


def test_too_little_audio_is_refused(tmp_path):
    report = dataset.check(make_dataset(tmp_path, lines=24, seconds=2.0))
    assert any("at least 3 are needed" in e for e in report.errors)


# -- manifests -------------------------------------------------------------------


def test_manifests_carry_the_emotion_direction_and_spoken_text(tmp_path):
    folder = make_dataset(tmp_path)
    report = dataset.check(folder)
    out = dataset.write_manifests(report, "voxcpm2", tmp_path / "run", normalize_text)
    assert (out["train_lines"], out["val_lines"]) == (22, 2)
    rows = [json.loads(r) for split in ("train", "val")
            for r in out[split].read_text(encoding="utf-8").splitlines()]
    by_audio = {Path(r["audio"]).stem: r["text"] for r in rows}
    # l003: "excited", intensity 1 -> the written direction VoxCPM2 gets at generation.
    assert by_audio["l003"].startswith("(slightly excited, energetic)")
    # l008: "neutral" has no direction; digits are spoken as Hindi words.
    assert by_audio["l008"] == normalize_text("आज हम 8 नए words सीखेंगे।", "hi")
    assert "8" not in by_audio["l008"]
    # The same text the runner sends for that line.
    line = next(x for x in report.script.lines if x.id == "l003")
    form, _, _ = runner.build_form(runner.RunRequest(report.script, "voxcpm2"), line, normalize_text)
    assert by_audio["l003"] == f"({form['emotion']}){form['text']}"


def test_training_rows_carry_durations_and_same_emotion_references(tmp_path):
    report = dataset.check(make_dataset(tmp_path))
    out = dataset.write_manifests(report, "voxcpm2", tmp_path / "run", normalize_text)
    train = [json.loads(r) for r in out["train"].read_text(encoding="utf-8").splitlines()]
    val = [json.loads(r) for r in out["val"].read_text(encoding="utf-8").splitlines()]
    assert all(r["duration"] == 9.0 for r in train + val)
    assert all("ref_audio" not in r for r in val)
    with_ref = [r for r in train if r["ref_audio"]]
    assert len(with_ref) == out["ref_lines"] == round(len(train) * dataset.REF_SHARE)
    emotion = {f"l{i:03d}": EMOTIONS[i % 8] for i in range(1, 25)}
    for row in with_ref:
        line, ref = Path(row["audio"]).stem, Path(row["ref_audio"]).stem
        assert ref != line and emotion[ref] == emotion[line] and row["ref_duration"] == 9.0
    assert all(r["ref_audio"] is None and r["ref_duration"] is None for r in train if r not in with_ref)


def test_a_frozen_direction_table_is_what_training_reads(tmp_path):
    report = dataset.check(make_dataset(tmp_path))
    table = dataset.directions("voxcpm2")
    assert set(table) == set(EMOTIONS) and set(table["excited"]) == {"1", "2", "3"}
    table["excited"]["1"] = "frozen words"
    out = dataset.write_manifests(report, "voxcpm2", tmp_path / "run", normalize_text, table=table)
    rows = {Path(r["audio"]).stem: r["text"] for split in ("train", "val")
            for r in (json.loads(x) for x in out[split].read_text(encoding="utf-8").splitlines())}
    assert rows["l003"].startswith("(frozen words)")


def test_the_manifest_hash_follows_the_data_not_the_folder(tmp_path):
    folder = make_dataset(tmp_path)
    first = dataset.write_manifests(dataset.check(folder), "voxcpm2", tmp_path / "a", normalize_text)
    again = dataset.write_manifests(dataset.check(folder), "voxcpm2", tmp_path / "b", normalize_text)
    assert first["sha256"] == again["sha256"]
    _tone(folder / "audio" / "l001.wav", 9.0, level=0.3)
    changed = dataset.write_manifests(dataset.check(folder), "voxcpm2", tmp_path / "c", normalize_text)
    assert first["sha256"] != changed["sha256"]


def test_steps_and_checkpoints_follow_the_data():
    per_epoch = 160 / voxcpm_lora.per_step()
    assert voxcpm_lora.default_steps(160) == round(voxcpm_lora.TARGET_EPOCHS * per_epoch)
    assert voxcpm_lora.default_steps(10) == voxcpm_lora.MIN_STEPS
    assert voxcpm_lora.default_steps(100_000) == voxcpm_lora.MAX_STEPS
    assert voxcpm_lora.checkpoint_steps(60, 160) == [10, 20, 30, 40, 50, 60]  # one per epoch
    many = voxcpm_lora.checkpoint_steps(2000, 160)
    assert len(many) <= voxcpm_lora.MAX_CHECKPOINTS + 1 and many[-1] == 2000
    assert voxcpm_lora.checkpoint_steps(12, 22) == [5, 10, 12]


# -- registry ----------------------------------------------------------------------


def _checkpoint(root: Path, r: int = 32, name: str = "best") -> Path:
    best = root / name
    best.mkdir(parents=True)
    (best / registry.WEIGHTS_FILE).write_bytes(b"weights")
    (best / registry.CONFIG_FILE).write_text(json.dumps({"lora_config": {"r": r}}), encoding="utf-8")
    return best


PASSED = {"gate": {"passed": True, "reasons": []}}


def test_adapters_are_versioned_activated_listed_and_deleted(tmp_path):
    best = _checkpoint(tmp_path)
    assert registry.register("voxcpm2", "teacher_1", best, {**PASSED, "note": "first"}) == "v001"
    assert registry.register("voxcpm2", "teacher_1", best, PASSED) == "v002"
    assert registry.active("voxcpm2", "teacher_1") is None
    assert registry.activate("voxcpm2", "teacher_1", "v002") == "voxcpm2-lora/teacher_1/v002"
    assert registry.active("voxcpm2", "teacher_1") == "voxcpm2-lora/teacher_1/v002"
    cards = registry.listing("voxcpm2", "teacher_1")
    assert [(c["version"], c["active"]) for c in cards] == [("v001", False), ("v002", True)]
    assert cards[0]["note"] == "first" and cards[0]["activation_problems"] == []
    engine, folder = registry.resolve("voxcpm2-lora/teacher_1/v001")
    assert engine == "voxcpm2" and (folder / registry.WEIGHTS_FILE).is_file()
    registry.delete("voxcpm2", "teacher_1", "v002")
    assert registry.active("voxcpm2", "teacher_1") is None


@pytest.mark.parametrize("card, needle", [
    ({}, "trained before quality checks"),
    ({"gate": {"passed": False, "reasons": ["cer 0.200 vs 0.050"], "against": "the base model"}},
     "failed the quality check against the base model: cer 0.200"),
    ({**PASSED, "listening": {"required": True}}, "blind listening test first: 0 of 16"),
])
def test_only_adapters_that_passed_their_checks_can_be_activated(tmp_path, card, needle):
    registry.register("voxcpm2", "teacher_1", _checkpoint(tmp_path), card)
    with pytest.raises(registry.NotAllowed, match=needle):
        registry.activate("voxcpm2", "teacher_1", "v001")
    assert needle in " ".join(registry.listing("voxcpm2")[0]["activation_problems"])


def _vote_after(adapter: str, folder: Path, votes: int) -> None:
    sid = listening.start(adapter, folder)["session_id"]
    for pair in listening.pairs(folder)[:votes]:
        a = listening.audio(folder, sid, pair, "a").read_bytes()
        listening.vote(adapter, sid, pair, "a" if a == b"after" else "b")


def _with_listening(root: Path, pairs: int) -> dict:
    for side in ("before", "after"):
        (root / side).mkdir(parents=True)
        for i in range(pairs):
            (root / side / f"l{i:02d}.wav").write_bytes(side.encode())
    return {"listening/before": root / "before", "listening/after": root / "after"}


def test_a_grpo_adapter_activates_after_listeners_prefer_it(tmp_path):
    extra = _with_listening(tmp_path / "takes", listening.MIN_VOTES)
    card = {**PASSED, "listening": {"required": True}}
    registry.register("voxcpm2", "teacher_1", _checkpoint(tmp_path), card, extra=extra)
    folder = registry.adapter_dir("voxcpm2", "teacher_1", "v001")
    _vote_after("voxcpm2-lora/teacher_1/v001", folder, listening.MIN_VOTES)
    assert registry.activate("voxcpm2", "teacher_1", "v001") == "voxcpm2-lora/teacher_1/v001"


def test_a_deleted_adapters_votes_do_not_carry_to_the_next_version(tmp_path):
    extra = _with_listening(tmp_path / "takes", listening.MIN_VOTES)
    card = {**PASSED, "listening": {"required": True}}
    best = _checkpoint(tmp_path)
    registry.register("voxcpm2", "teacher_1", best, card, extra=extra)
    _vote_after("voxcpm2-lora/teacher_1/v001", registry.adapter_dir("voxcpm2", "teacher_1", "v001"),
                listening.MIN_VOTES)
    registry.delete("voxcpm2", "teacher_1", "v001")
    assert registry.register("voxcpm2", "teacher_1", best, card, extra=extra) == "v001"
    with pytest.raises(registry.NotAllowed, match="0 of 16"):
        registry.activate("voxcpm2", "teacher_1", "v001")


@pytest.mark.parametrize("bad", [
    "", "voxcpm2-lora/teacher_1", "voxcpm2-lora/../v001", "voxcpm2-lora/teacher_1/../../x",
    "other-lora/teacher_1/v001", "voxcpm2-lora/teacher_1/v009", "voxcpm2-lora/teacher_1/1",
])
def test_adapter_ids_never_resolve_outside_the_registry(tmp_path, bad):
    registry.register("voxcpm2", "teacher_1", _checkpoint(tmp_path), {})
    with pytest.raises(registry.InvalidAdapter):
        registry.resolve(bad)


def test_activating_a_missing_version_is_refused():
    with pytest.raises(registry.InvalidAdapter):
        registry.activate("voxcpm2", "teacher_1", "v001")


# -- the runner with an adapter ---------------------------------------------------------


def test_the_runner_uses_the_voices_active_adapter_without_a_reference(tmp_path):
    registry.register("voxcpm2", "teacher_1", _checkpoint(tmp_path), PASSED)
    registry.activate("voxcpm2", "teacher_1", "v001")
    emotion_refs.save("teacher_1", "excited", _wav_bytes(), "वाह!")
    doc = {"id": "scr_0003", "kind": "generation", "language": "hi-en",
           "lines": [{"id": "l01", "text": "वाह, सही जवाब!", "emotion": "excited", "intensity": 3}]}
    request = runner.RunRequest(script.parse(doc), engine="voxcpm2", profile_id="teacher_1")
    form, files, meta = runner.build_form(request, request.script.lines[0], normalize_text)
    assert form["adapter"] == "voxcpm2-lora/teacher_1/v001"
    assert "profile_id" not in form and files == {}
    # A card without a direction table falls back to the emotion map.
    assert form["emotion"] == "very excited, energetic"
    assert meta["adapter"] == "voxcpm2-lora/teacher_1/v001" and meta["emotion_method"] == "instruct"
    # Other engines ignore a VoxCPM2 adapter and keep the profile.
    chatter = runner.RunRequest(request.script, engine="chatterbox-hi", profile_id="teacher_1")
    form, _, meta = runner.build_form(chatter, chatter.script.lines[0], normalize_text)
    assert "adapter" not in form and meta["adapter"] is None


def test_the_runner_sends_the_directions_the_adapter_was_trained_on(tmp_path):
    table = dataset.directions("voxcpm2")
    table["excited"]["3"] = "words from training"
    table["neutral"]["2"] = ""
    registry.register("voxcpm2", "teacher_1", _checkpoint(tmp_path), {**PASSED, "directions": table})
    registry.activate("voxcpm2", "teacher_1", "v001")
    doc = {"id": "scr_0003", "kind": "generation", "language": "hi-en", "lines": [
        {"id": "l01", "text": "वाह!", "emotion": "excited", "intensity": 3},
        {"id": "l02", "text": "ठीक है।", "emotion": "neutral", "intensity": 2}]}
    request = runner.RunRequest(script.parse(doc), engine="voxcpm2", profile_id="teacher_1")
    excited, _, meta = runner.build_form(request, request.script.lines[0], normalize_text)
    assert excited["emotion"] == "words from training" and meta["emotion_direction"] == "words from training"
    neutral, _, _ = runner.build_form(request, request.script.lines[1], normalize_text)
    assert "emotion" not in neutral


def _wav_bytes() -> bytes:
    import io

    buf = io.BytesIO()
    t = np.arange(24_000 * 5) / 24_000
    sf.write(buf, 0.2 * np.sin(2 * np.pi * 220 * t), 24_000, format="WAV")
    return buf.getvalue()


# -- /generate's adapter field ---------------------------------------------------------


class _Plain:
    pass


class _Adapters:
    supports_adapters = True


class _Emotion:
    supports_emotion = True


def test_generate_forwards_each_extra_only_to_engines_that_take_it():
    from api.routers.generation import _engine_extra_kwargs

    extra = {"emo_text": "happy", "emo_alpha": 0.6, "adapter": "/models/x"}
    assert _engine_extra_kwargs(_Plain(), extra) == {}
    assert _engine_extra_kwargs(_Adapters(), extra) == {"adapter": "/models/x"}
    assert _engine_extra_kwargs(_Emotion(), extra) == {"emo_text": "happy", "emo_alpha": 0.6}
    assert _engine_extra_kwargs(_Plain(), None) == {}


def test_generate_resolves_adapters_strictly(tmp_path):
    from api.routers.generation import _resolve_adapter

    registry.register("voxcpm2", "teacher_1", _checkpoint(tmp_path), {})
    folder = _resolve_adapter(_Adapters, "voxcpm2", "voxcpm2-lora/teacher_1/v001")
    assert Path(folder) == registry.adapter_dir("voxcpm2", "teacher_1", "v001")
    for cls, engine, ident, needle in [
        (_Plain, "voxcpm2", "voxcpm2-lora/teacher_1/v001", "can't use a trained"),
        (_Adapters, "voxcpm2", "voxcpm2-lora/teacher_1/v404", "does not exist"),
        (_Adapters, "chatterbox-hi", "voxcpm2-lora/teacher_1/v001", "trained for voxcpm2"),
    ]:
        with pytest.raises(HTTPException) as caught:
            _resolve_adapter(cls, engine, ident)
        assert caught.value.status_code == 422 and needle in caught.value.detail


# -- the VoxCPM2 sidecar applies adapters ---------------------------------------------------


class _FakeModel:
    def __init__(self, lora):
        self.lora = lora
        self.loaded: list[str] = []
        self.enabled: list[bool] = []
        self.skip = False

    def load_lora(self, path):
        self.loaded.append(path)
        return (["a.lora_A"], ["x"] if self.skip else [])

    def set_lora_enabled(self, enabled):
        self.enabled.append(enabled)


@pytest.fixture
def sidecar(monkeypatch):
    from engines.voxcpm2_subprocess import main as sc

    built: list[_FakeModel] = []

    def load(stdout, lora=None):
        if sc._MODEL is None:
            sc._ADAPTER.update(lora=lora, path=None)
            sc._MODEL = _FakeModel(lora)
            built.append(sc._MODEL)
        return sc._MODEL

    monkeypatch.setattr(sc, "_MODEL", None)
    monkeypatch.setattr(sc, "_ADAPTER", {"lora": None, "path": None})
    monkeypatch.setattr(sc, "_load_model", load)
    return sc, built


def _adapter(root: Path, name: str, r: int = 32) -> str:
    folder = root / name
    folder.mkdir()
    (folder / "lora_config.json").write_text(json.dumps({"lora_config": {"r": r}}), encoding="utf-8")
    return str(folder)


def test_sidecar_builds_lora_layers_once_and_switches_adapters(sidecar, tmp_path):
    sc, built = sidecar
    plain = sc._model_for(None, None)                      # no adapter: plain model
    a, b, wide = _adapter(tmp_path, "a"), _adapter(tmp_path, "b"), _adapter(tmp_path, "c", r=64)
    model = sc._model_for(None, a)                         # rebuilt with LoRA layers
    assert model is not plain and model.lora == {"r": 32} and model.loaded == [a]
    assert sc._model_for(None, a) is model and model.loaded == [a]   # cached weights
    sc._model_for(None, b)
    assert model.loaded == [a, b]                          # same layout: swap weights only
    sc._model_for(None, None)
    assert model.enabled[-1] is False                      # adapter off, layers kept
    assert sc._model_for(None, wide).lora == {"r": 64}     # other layout: rebuild
    assert len(built) == 3


def test_sidecar_refuses_an_adapter_that_does_not_fit(sidecar, tmp_path):
    sc, _ = sidecar
    sc._model_for(None, None)
    folder = _adapter(tmp_path, "a")
    sc._MODEL = None
    model = sc._load_model(None, {"r": 32})
    model.skip = True
    with pytest.raises(ValueError, match="does not fit"):
        sc._model_for(None, folder)


# -- the training job, with a stand-in trainer -------------------------------------------------

# Speaks the real trainer's protocol: events on stdout, scoring requests
# answered on stdin. Each "take" is a JSON file holding the error rate the
# fake scorer should report, so a test decides how good each checkpoint is.
FAKE_TRAINER = textwrap.dedent("""
    import json, sys, time
    from pathlib import Path
    cfg = json.loads(Path(sys.argv[-1]).read_text(encoding="utf-8"))
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    mode = (out.parent / "MODE").read_text().strip()
    asked = [0]
    def say(event):
        print(json.dumps(event), flush=True)
    def evaluate(label, cer):
        folder = Path(cfg["eval"]["dir"]) / label
        folder.mkdir(parents=True, exist_ok=True)
        items = []
        for line in cfg["eval"]["lines"][:4]:
            wav = folder / (line["id"] + ".wav")
            wav.write_text(json.dumps({"cer": cer}))
            items.append({"key": line["id"], "wav": str(wav), "spoken": line["spoken"],
                          "emotion": line["emotion"]})
        asked[0] += 1
        say({"type": "score", "id": asked[0], "purpose": "eval", "label": label, "items": items})
        reply = json.loads(sys.stdin.readline())
        assert reply["id"] == asked[0], reply
        return reply["continue"]
    say({"type": "stage", "stage": "loading_model"})
    if mode == "fail":
        say({"type": "error", "message": "CUDA out of memory"})
        sys.exit(1)
    state = out / "state.pt"
    resumed = cfg.get("resume") and state.is_file()
    saved = json.loads(state.read_text())["saved"] if resumed else []
    first = json.loads(state.read_text())["step"] + 1 if resumed else 1
    say({"type": "stage", "stage": "training", "start_step": first - 1})
    if not resumed and not cfg["eval"].get("skip_base"):
        evaluate("base", 0.10)
    stopped_early = False
    for step in range(first, cfg["steps"] + 1):
        if Path(cfg["stop_file"]).exists():
            say({"type": "stopped", "step": step})
            sys.exit(3)
        say({"type": "progress", "step": step, "steps": cfg["steps"], "loss": 1.0 / step, "eta_s": 0})
        if mode == "slow":
            time.sleep(0.2)
        if step not in cfg["checkpoint_steps"]:
            continue
        label = "step-%06d" % step
        (out / label).mkdir()
        (out / label / "lora_weights.safetensors").write_bytes(b"w" + label.encode())
        (out / label / "lora_config.json").write_text(json.dumps({"lora_config": cfg["lora"]}))
        saved.append(label)
        state.write_text(json.dumps({"step": step, "saved": saved}))
        n = len(saved)
        cer = 0.10 + 0.05 * n if mode == "worse" else 0.10 - 0.01 * n
        if not evaluate(label, cer):
            stopped_early = step < cfg["steps"]
            break
        if mode == "crash":
            say({"type": "error", "message": "the PC rebooted"})
            sys.exit(1)
    say({"type": "done", "checkpoints": saved, "history": [], "stopped_early": stopped_early, "seconds": 1})
""")


class FakeScorer:
    """Reads a take's error rate from the stand-in's JSON; real recordings score well."""

    def __init__(self):
        self.released = 0
        self.scored: list[str] = []

    def score(self, path, spoken, *, emotion=None, voice=None, quality=True):
        raw = Path(path).read_bytes()
        cer = json.loads(raw)["cer"] if raw.startswith(b"{") else 0.02
        self.scored.append(Path(path).parent.name)
        return {"cer": cer, "sane": cer < 0.35, "problems": [], "transcript": spoken, "clipped": 0.0,
                "sim": 0.8 if voice is not None else None, "dnsmos": {"ovrl": 3.6},
                "prosody": {"f0_std_st": 2.0, "f0_range_st": 7.0, "energy_std_db": 5.0},
                "prosody_match": 0.7}

    def embed(self, audio):
        return np.ones(4, dtype=np.float32)

    def release(self):
        self.released += 1


@pytest.fixture
def fake_trainer(tmp_path, monkeypatch):
    path = tmp_path / "fake_train.py"
    path.write_text(FAKE_TRAINER, encoding="utf-8")
    monkeypatch.setattr(voxcpm_lora, "SIDECAR_DIR", tmp_path)
    monkeypatch.setattr(voxcpm_lora, "TRAINER", path)
    monkeypatch.setattr(voxcpm_lora, "base_model", lambda: ("openbmb/VoxCPM2", "rev123"))
    real_write = dataset.write_manifests

    def write(report, engine, out_dir, normalize, **kwargs):
        result = real_write(report, engine, out_dir, normalize, **kwargs)
        (out_dir / "MODE").write_text(fake_trainer.mode)
        return result

    monkeypatch.setattr(dataset, "write_manifests", write)
    fake_trainer.mode = "ok"
    fake_trainer.scorer = FakeScorer()
    return fake_trainer


async def _free():
    return None


async def _collect(request, scorer, freed=None):
    async def free_gpu():
        if freed is not None:
            freed.append(True)

    return [e async for e in voxcpm_lora.run(request, normalize_text, free_gpu, python=Path(sys.executable),
                                             pretrained=Path("/base"), scorer=scorer)]


def _done(events):
    assert events[-1]["type"] == "done", events[-3:]
    return events[-1]


def test_a_training_run_registers_its_best_checkpoint_with_its_scores(tmp_path, fake_trainer):
    freed: list = []
    request = voxcpm_lora.TrainRequest(make_dataset(tmp_path), "teacher_1", steps=12)
    events = asyncio.run(_collect(request, fake_trainer.scorer, freed))
    assert freed == [True] and fake_trainer.scorer.released == 1 and gpu.holder() is None
    stages = [e.get("stage") for e in events if e["type"] == "progress"]
    assert stages[:2] == ["freeing_gpu", "checking_recordings"] and "loading_model" in stages
    report = next(e for e in events if e["type"] == "data_report")
    assert report["checked"] and report["kept"] == 24 and report["excluded"] == {}
    assert [e["label"] for e in events if e["type"] == "evaluation"] == [
        "base", "step-000005", "step-000010", "step-000012"]
    done = _done(events)
    assert done["adapter_id"] == "voxcpm2-lora/teacher_1/v001" and done["checkpoint"] == "step-000012"
    assert done["gate"]["passed"] and done["can_activate"]

    card = registry.listing("voxcpm2", "teacher_1")[0]
    assert card["speaker"]["id"] == "spk_001" and card["method"] == "lora"
    assert card["base_model"] == {"repo": "openbmb/VoxCPM2", "revision": "rev123", "licence": "apache-2.0"}
    assert card["dataset"]["train_lines"] == 22 and card["dataset"]["sha256"] and card["training"]["steps"] == 12
    assert card["evaluation"]["baseline"]["label"] == "base" and card["evaluation"]["chosen"]["summary"]["cer"] == 0.07
    assert set(card["evaluation"]["checkpoints"]) == {"step-000005", "step-000010", "step-000012"}
    assert card["directions"]["excited"]["1"] == dataset.directions("voxcpm2")["excited"]["1"]
    folder = registry.adapter_dir("voxcpm2", "teacher_1", "v001")
    assert (folder / registry.WEIGHTS_FILE).read_bytes() == b"wstep-000012"
    assert (folder / "voice.json").is_file() and len(listening.pairs(folder)) == 4
    run = next((paths.data_dir() / "train-runs").iterdir())
    assert not (run / "checkpoints").exists() and not (run / "eval").exists()
    assert not list((run / "clean").glob("*.wav")) and (run / "clean" / "report.json").is_file()
    assert registry.activate("voxcpm2", "teacher_1", "v001")


def test_training_stops_once_checkpoints_stop_improving_and_a_worse_voice_cannot_be_used(tmp_path, fake_trainer):
    fake_trainer.mode = "worse"
    request = voxcpm_lora.TrainRequest(make_dataset(tmp_path), "teacher_1", steps=60)
    events = asyncio.run(_collect(request, fake_trainer.scorer))
    evaluated = [e["label"] for e in events if e["type"] == "evaluation"]
    # Patience 2 would stop at step 24; the run's minimum of 40 steps comes first.
    assert evaluated == ["base", "step-000008", "step-000016", "step-000024", "step-000032", "step-000040"]
    assert [e["continue"] for e in events if e["type"] == "evaluation"][-1] is False
    done = _done(events)
    assert done["checkpoint"] == "step-000008" and not done["gate"]["passed"] and not done["can_activate"]
    assert "cer" in done["gate"]["reasons"][0] and "quality check" in done["activation_problems"][0]
    assert registry.listing("voxcpm2")[0]["training"]["stopped_early"] is True
    with pytest.raises(registry.NotAllowed):
        registry.activate("voxcpm2", "teacher_1", "v001")


def _summary_items(cer: float, sim: float) -> list[dict]:
    return [{"cer": cer, "sane": True, "sim": sim, "dnsmos": {"ovrl": 3.0}, "prosody_match": 0.5,
             "emotion": "neutral"}] * 4


def test_early_stop_waits_while_the_voice_is_still_being_learned(tmp_path):
    """The first self-test run: words settled at once, the voice crept up, and the old
    rule (rank only, words weighted 3x) stopped it at step 15 of 40."""
    from lingo.train import jobrun

    def run(min_steps, checkpoints):
        evals = jobrun.Evaluations(tmp_path / f"evals-{min_steps}-{len(checkpoints)}.json", "base", min_steps)
        evals.add("base", _summary_items(0.058, 0.65))
        answers = []
        for step, cer, sim in checkpoints:
            evals.add(f"step-{step:06d}", _summary_items(cer, sim))
            answers.append(evals.keep_going())
        return answers

    real = [(5, 0.0205, 0.1597), (10, 0.0322, 0.158), (15, 0.0264, 0.176)]
    ranks = [jobrun.gate.rank(jobrun.gate.summary(_summary_items(c, s))) for _, c, s in real]
    assert max(ranks[1:]) < ranks[0]  # what the old rule saw: no improvement, stop
    assert run(0, real) == [True, True, True]  # the voice rose 0.016: keep going
    # Once the voice stops rising too, training stops.
    assert run(0, [*real, (20, 0.026, 0.17), (25, 0.025, 0.172)])[-1] is False
    # A voice already as good as the baseline's is not "still learning".
    assert run(0, [(5, 0.02, 0.70), (10, 0.03, 0.71), (15, 0.03, 0.715)])[-1] is False
    # No early stop before the run's minimum steps, whatever the scores.
    flat = [(step, 0.03, 0.16) for step in (5, 10, 15, 20, 25, 30, 35, 40)]
    assert run(40, flat) == [True] * 7 + [False]


def test_a_crashed_run_resumes_from_its_last_checkpoint(tmp_path, fake_trainer):
    fake_trainer.mode = "crash"
    request = voxcpm_lora.TrainRequest(make_dataset(tmp_path), "teacher_1", steps=12)
    events = asyncio.run(_collect(request, fake_trainer.scorer))
    assert events[-1]["type"] == "error" and events[-1]["resumable"] and "rebooted" in events[-1]["reason"]
    assert registry.listing("voxcpm2") == [] and gpu.holder() is None
    run_id = events[-1]["run_id"]
    run = paths.data_dir() / "train-runs" / run_id
    (run / "MODE").write_text("ok")
    (run / "STOP").touch()  # left over from a cancel: must not stop the resumed run

    async def resumed():
        return [e async for e in voxcpm_lora.resume(run_id, normalize_text, _free, python=Path(sys.executable),
                                                    scorer=fake_trainer.scorer)]

    events = asyncio.run(resumed())
    assert json.loads((run / "config.json").read_text(encoding="utf-8"))["eval"]["skip_base"] is True
    assert [e["label"] for e in events if e["type"] == "evaluation"] == ["step-000010", "step-000012"]
    done = _done(events)
    assert done["gate"]["passed"] and done["checkpoint"] == "step-000012"
    assert set(registry.listing("voxcpm2")[0]["evaluation"]["checkpoints"]) == {
        "step-000005", "step-000010", "step-000012"}


def test_a_failed_run_reports_the_trainers_reason_and_registers_nothing(tmp_path, fake_trainer):
    fake_trainer.mode = "fail"
    request = voxcpm_lora.TrainRequest(make_dataset(tmp_path), "teacher_1", steps=5)
    events = asyncio.run(_collect(request, fake_trainer.scorer))
    assert events[-1]["type"] == "error" and "out of memory" in events[-1]["reason"]
    assert not events[-1]["resumable"]
    assert registry.listing("voxcpm2") == [] and gpu.holder() is None


def test_an_invalid_dataset_never_reaches_the_gpu(tmp_path, fake_trainer):
    freed: list = []
    folder = make_dataset(tmp_path, covers=["voice"])
    events = asyncio.run(_collect(voxcpm_lora.TrainRequest(folder, "teacher_1"), fake_trainer.scorer, freed))
    assert events == [{"type": "error", "error_code": "lingo_dataset_invalid", "reason": events[0]["reason"]}]
    assert freed == []


def test_recordings_that_fail_the_checks_are_left_out_and_listed(tmp_path, fake_trainer):
    folder = make_dataset(tmp_path)
    scorer = fake_trainer.scorer
    real = scorer.score

    def score(path, spoken, **kwargs):
        result = real(path, spoken, **kwargs)
        if Path(path).stem == "l002":
            result.update(cer=0.6, transcript="कुछ और")
        if Path(path).stem == "l003":
            result["dnsmos"] = {"ovrl": 2.1}
        return result

    scorer.score = score
    from lingo.train import clean

    report = dataset.check(folder)
    cleaned = clean.run(report, tmp_path / "clean", normalize_text, scorer)
    assert set(cleaned.excluded) == {"l002", "l003"} and cleaned.ok
    assert "doesn't match its script line" in cleaned.excluded["l002"][0]
    assert "noisy" in cleaned.excluded["l003"][0]
    assert len(cleaned.kept) == 22 and cleaned.checked and cleaned.voice_embedding is not None
    assert set(cleaned.prosody_targets) == set(EMOTIONS)
    # The clean copies are trimmed and levelled; the originals are untouched.
    copy = next(r for r in cleaned.kept if r.line.id == "l001")
    audio, rate = sf.read(copy.path)
    assert copy.path.parent == tmp_path / "clean" and sf.info(copy.path).subtype == "PCM_24"
    from lingo.eval import signal

    assert signal.loudness_lufs(audio, rate) == pytest.approx(clean.TARGET_LUFS, abs=0.5)
    assert sf.read(folder / "audio" / "l001.wav")[0].max() == pytest.approx(0.2, abs=1e-3)


def test_too_many_failed_recordings_stop_the_run(tmp_path, fake_trainer):
    from lingo.train import clean

    scorer = fake_trainer.scorer
    real = scorer.score
    scorer.score = lambda path, spoken, **kw: {**real(path, spoken, **kw), "cer": 0.9}
    cleaned = clean.run(dataset.check(make_dataset(tmp_path)), tmp_path / "clean", normalize_text, scorer)
    assert not cleaned.ok and "24 of 24 recordings failed" in cleaned.errors[0]


def test_a_run_can_lower_the_noise_limit_and_records_it(tmp_path, fake_trainer):
    from lingo.train import clean

    scorer = fake_trainer.scorer
    real = scorer.score
    scorer.score = lambda path, spoken, **kw: {**real(path, spoken, **kw), "dnsmos": {"ovrl": 2.6}}
    folder = make_dataset(tmp_path)
    # A home recording: the normal limit leaves every take out, and the run stops.
    normal = asyncio.run(_collect(voxcpm_lora.TrainRequest(folder, "teacher_1", steps=12), scorer))
    assert normal[-1]["type"] == "error" and "24 of 24 recordings failed" in normal[-1]["reason"]
    assert "noisy (DNSMOS 2.60 < 3)" in normal[-1]["excluded"]["l001"][0]
    # Lowered for a pipeline test: they are kept, the report warns, and the adapter records the limit.
    events = asyncio.run(_collect(voxcpm_lora.TrainRequest(folder, "teacher_1", steps=12, min_dnsmos=2.5), scorer))
    report = next(e for e in events if e["type"] == "data_report")
    assert report["kept"] == 24 and report["min_dnsmos"] == 2.5
    assert any("lowered to DNSMOS 2.5" in w and "pipeline tests only" in w for w in report["warnings"])
    _done(events)
    assert registry.listing("voxcpm2", "teacher_1")[0]["dataset"]["min_dnsmos"] == 2.5
    with pytest.raises(ValueError, match="between 2.0 and 5.0"):
        clean.run(dataset.check(folder), tmp_path / "clean", normalize_text, scorer, min_ovrl=1.5)


def test_without_the_checks_recordings_are_only_tidied(tmp_path):
    from lingo.train import clean

    cleaned = clean.run(dataset.check(make_dataset(tmp_path)), tmp_path / "clean", normalize_text)
    assert cleaned.ok and not cleaned.checked and len(cleaned.kept) == 24
    assert "only trimmed and levelled" in cleaned.warnings[0]


@pytest.mark.parametrize("how", ["close", "cancel"])
def test_cancelling_stops_the_trainer_through_its_stop_file(tmp_path, fake_trainer, how):
    fake_trainer.mode = "slow"
    request = voxcpm_lora.TrainRequest(make_dataset(tmp_path), "teacher_1", steps=500)

    async def scenario():
        agen = voxcpm_lora.run(request, normalize_text, _free, python=Path(sys.executable),
                               pretrained=Path("/base"), scorer=fake_trainer.scorer)
        if how == "close":  # the stream is closed between two events
            async for event in agen:
                if event.get("stage") == "training":
                    break
            await agen.aclose()
            return
        training = asyncio.Event()

        async def consume():  # the task is cancelled while waiting for a line
            async for event in agen:
                if event.get("stage") == "training":
                    training.set()

        task = asyncio.create_task(consume())
        await training.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    runs = list((paths.data_dir() / "train-runs").iterdir())
    assert (runs[0] / "STOP").exists()
    log = (runs[0] / "train.log").read_text(encoding="utf-8")
    assert "Traceback" not in log
    assert registry.listing("voxcpm2") == [] and gpu.holder() is None


def test_only_one_job_holds_the_gpu(tmp_path, fake_trainer):
    gpu.claim("GRPO for voice someone")
    try:
        request = voxcpm_lora.TrainRequest(make_dataset(tmp_path), "teacher_1", steps=12)
        events = asyncio.run(_collect(request, fake_trainer.scorer))
        assert events[-1]["error_code"] == "lingo_training_unavailable" and "GRPO" in events[-1]["reason"]
    finally:
        gpu.release("GRPO for voice someone")


# -- GRPO starts only from an adapter that earned it -------------------------------------------


async def _grpo(request, scorer):
    return [e async for e in voxcpm_grpo.run(request, normalize_text, _free, python=Path(sys.executable),
                                             pretrained=Path("/base"), scorer=scorer)]


def test_grpo_refuses_adapters_without_a_passed_gate_or_their_measurements(tmp_path):
    scorer = FakeScorer()
    best = _checkpoint(tmp_path)
    registry.register("voxcpm2", "teacher_1", best, {"gate": {"passed": False}})
    registry.register("voxcpm2", "teacher_1", best, PASSED)  # no voice.json, no directions
    cases = [("v009", "does not exist"), ("v001", "passed its quality check"), ("v002", "predates quality checks")]
    for version, needle in cases:
        events = asyncio.run(_grpo(voxcpm_grpo.GrpoRequest("teacher_1", version), scorer))
        assert events[-1]["type"] == "error" and needle in events[-1]["reason"], events
    assert gpu.holder() is None


def test_grpo_checks_consent_again(tmp_path):
    folder = make_dataset(tmp_path)
    voice = tmp_path / "voice.json"
    voice.write_text(json.dumps({"embedding": [1, 0], "prosody_targets": {}}), encoding="utf-8")
    card = {**PASSED, "directions": dataset.directions("voxcpm2"), "dataset": {"folder": str(folder)}}
    registry.register("voxcpm2", "teacher_1", _checkpoint(tmp_path), card, extra={"voice.json": voice})
    speaker = json.loads((folder / "speaker.json").read_text(encoding="utf-8"))
    speaker["consent"]["withdrawn"] = "2026-12-01"
    (folder / "speaker.json").write_text(json.dumps(speaker), encoding="utf-8")
    events = asyncio.run(_grpo(voxcpm_grpo.GrpoRequest("teacher_1", "v001"), FakeScorer()))
    assert events[-1]["error_code"] == "lingo_dataset_invalid" and "withdrew consent" in events[-1]["reason"]


# -- API -------------------------------------------------------------------------------------------


@pytest.fixture
def client():
    from api.routers import lingo as lingo_router

    app = FastAPI()
    app.include_router(lingo_router.router)
    return TestClient(app, client=("127.0.0.1", 5000))


def test_check_and_train_endpoints(client, tmp_path, monkeypatch):
    folder = make_dataset(tmp_path)
    body = client.post("/lingo/train/voxcpm2/check", json={"dataset_dir": str(folder)}).json()
    assert body["ok"] and body["lines_usable"] == 24
    assert client.post("/lingo/train/indicf5/check", json={"dataset_dir": str(folder)}).status_code == 404

    bad = make_dataset(tmp_path / "bad", covers=["voice"])
    res = client.post("/lingo/train/voxcpm2", json={"dataset_dir": str(bad), "voice_id": "teacher_1"})
    assert res.status_code == 422 and not res.json()["detail"]["ok"]

    def unavailable():
        raise voxcpm_lora.TrainingUnavailable("VoxCPM2 isn't installed.")

    monkeypatch.setattr(voxcpm_lora, "trainer_python", unavailable)
    res = client.post("/lingo/train/voxcpm2", json={"dataset_dir": str(folder), "voice_id": "teacher_1"})
    assert res.status_code == 409 and "isn't installed" in res.json()["detail"]
    res = client.post("/lingo/train/voxcpm2", json={"dataset_dir": str(folder), "voice_id": "../x"})
    assert res.status_code == 400


def test_training_needs_the_quality_checks_and_a_free_gpu(client, tmp_path, monkeypatch):
    from lingo.eval import scorers

    folder = make_dataset(tmp_path)
    body = {"dataset_dir": str(folder), "voice_id": "teacher_1"}
    monkeypatch.setattr(voxcpm_lora, "trainer_python", lambda: Path(sys.executable))
    monkeypatch.setattr(voxcpm_lora, "pretrained_path", lambda: Path("/base"))
    monkeypatch.setattr(scorers, "status", lambda: {"whisper": True, "speaker": False, "dnsmos": True,
                                                    "ready": False})
    res = client.post("/lingo/train/voxcpm2", json=body)
    assert res.status_code == 409 and "quality checks" in res.json()["detail"]
    monkeypatch.setattr(scorers, "status", lambda: {"ready": True})
    gpu.claim("training voice other")
    try:
        res = client.post("/lingo/train/voxcpm2", json=body)
        assert res.status_code == 409 and "training voice other" in res.json()["detail"]
    finally:
        gpu.release("training voice other")


def test_resume_and_grpo_endpoints_validate_first(client, tmp_path):
    assert client.post("/lingo/train/voxcpm2/runs/..%2Fx/resume").status_code in (400, 404)
    assert client.post("/lingo/train/voxcpm2/runs/20261212-101010-abcdef/resume").status_code == 404
    assert client.post("/lingo/train/voxcpm2/grpo", json={"voice_id": "teacher_1", "version": "v001"}
                       ).status_code == 404
    registry.register("voxcpm2", "teacher_1", _checkpoint(tmp_path), {"gate": {"passed": False}})
    res = client.post("/lingo/train/voxcpm2/grpo", json={"voice_id": "teacher_1", "version": "v001"})
    assert res.status_code == 409 and "passed its quality check" in res.json()["detail"]


def test_adapter_endpoints(client, tmp_path):
    registry.register("voxcpm2", "teacher_1", _checkpoint(tmp_path), PASSED)
    registry.register("voxcpm2", "teacher_1", _checkpoint(tmp_path, name="bad"), {"gate": {"passed": False}})
    assert client.put("/lingo/adapters/voxcpm2/teacher_1/active", json={"version": "v001"}).json() == {
        "active": "voxcpm2-lora/teacher_1/v001"}
    res = client.put("/lingo/adapters/voxcpm2/teacher_1/active", json={"version": "v002"})
    assert res.status_code == 409 and "quality check" in res.json()["detail"]
    adapters = client.get("/lingo/adapters").json()["adapters"]
    assert [a["active"] for a in adapters] == [True, False] and adapters[1]["activation_problems"]
    assert client.put("/lingo/adapters/voxcpm2/teacher_1/active", json={"version": "v404"}).status_code == 404
    assert client.delete("/lingo/adapters/voxcpm2/teacher_1/active").json() == {"active": None}
    assert client.delete("/lingo/adapters/voxcpm2/teacher_1/active").status_code == 404
    assert client.delete("/lingo/adapters/voxcpm2/teacher_1/v001").json() == {"deleted": True}
    assert len(client.get("/lingo/adapters").json()["adapters"]) == 1


def test_listening_endpoints_keep_the_test_blind(client, tmp_path):
    extra = _with_listening(tmp_path / "takes", 2)
    registry.register("voxcpm2", "teacher_1", _checkpoint(tmp_path),
                      {**PASSED, "listening": {"required": True}}, extra=extra)
    base = "/lingo/adapters/voxcpm2/teacher_1/v001/listening"
    session = client.post(base).json()
    assert [p["pair_id"] for p in session["pairs"]] and session["vote"].endswith("/votes")
    for pair in session["pairs"]:
        res = client.get(pair["a"])
        assert res.status_code == 200 and res.headers["content-type"] == "audio/wav"
        assert "before" not in res.headers.get("content-disposition", "")
        assert "after" not in res.headers.get("content-disposition", "")
        choice = "a" if res.content == b"after" else "b"
        reply = client.post(session["vote"], json={"pair_id": pair["pair_id"], "choice": choice}).json()
        assert set(reply) == {"recorded", "votes"}  # no tally that would reveal the sides
    verdict = client.get(base).json()
    assert verdict["after"] == 2 and not verdict["passed"]
    sid = session["session_id"]
    assert client.get(f"{base}/{sid}/l00/c").status_code == 404
    assert client.get(f"{base}/nothex/l00/a").status_code == 400
    assert client.post(session["vote"], json={"pair_id": "l00", "choice": "maybe"}).status_code == 422
    assert client.post(f"{base}/{'0' * 16}/votes", json={"pair_id": "l00", "choice": "a"}).status_code == 404
    assert client.post("/lingo/adapters/voxcpm2/teacher_1/v009/listening").status_code == 404


def test_eval_status_reports_each_model(client, monkeypatch):
    from lingo.eval import scorers

    monkeypatch.setattr(scorers, "status", lambda: {"whisper": True, "speaker": True, "dnsmos": False,
                                                    "ready": False})
    assert client.get("/lingo/eval/status").json()["dnsmos"] is False


def test_the_trainer_script_reports_usage_and_failures_without_the_engine_venv(tmp_path, capsys):
    """It runs in VoxCPM2's venv, so it must import nothing heavy at module level."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("lingo_train_voxcpm", voxcpm_lora.TRAINER)
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    assert trainer.main(["train.py"]) == 2
    missing = tmp_path / "missing.json"
    assert trainer.main(["train.py", str(missing)]) == 1
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert json.loads(last)["type"] == "error"


@pytest.mark.parametrize("name", ["grpo.py"])
def test_the_grpo_script_imports_nothing_heavy_either(tmp_path, capsys, name):
    import importlib.util

    spec = importlib.util.spec_from_file_location("lingo_grpo_voxcpm", voxcpm_lora.SIDECAR_DIR / name)
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    assert trainer.main([name]) == 2
    assert trainer.main([name, str(tmp_path / "missing.json")]) == 1
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["type"] == "error"


def test_rollouts_are_scored_into_advantages_per_group(tmp_path):
    from lingo.train import jobrun

    items = []
    for group, cers in (("l01", (0.0, 0.3)), ("l02", (0.1, 0.1))):
        for n, cer in enumerate(cers):
            wav = tmp_path / f"{group}-{n}.wav"
            wav.write_text(json.dumps({"cer": cer}))
            items.append({"key": f"{group}-{n}", "wav": str(wav), "spoken": "x", "emotion": "neutral",
                          "group": group})
    bridge = jobrun.Bridge(FakeScorer(), None, jobrun.Evaluations(tmp_path / "evals.json", "start"))
    reply = asyncio.run(bridge.handle({"id": 7, "purpose": "rollout", "items": items}))
    assert reply["id"] == 7
    a = reply["advantages"]
    assert a[0] > 0 > a[1] and a[2] == a[3] == 0.0  # identical takes teach nothing
    assert 0 < reply["reward"] and not (tmp_path / "evals.json").exists()
    unknown = asyncio.run(bridge.handle({"id": 8, "purpose": "other"}))
    assert "unknown purpose" in unknown["error"]


def test_generate_waits_while_a_voice_trains_on_the_gpu():
    from api.routers import generation

    app = FastAPI()
    app.include_router(generation.router)
    gpu.claim("training voice teacher_1")
    try:
        with TestClient(app, client=("127.0.0.1", 5000)) as http:
            res = http.post("/generate", data={"text": "नमस्ते"})
        assert res.status_code == 409 and "training voice teacher_1" in res.json()["detail"]
    finally:
        gpu.release("training voice teacher_1")


def test_the_recording_kit_is_balanced_matches_its_sheet_and_holds_out_the_evaluation_lines():
    from collections import Counter

    kit = Path(__file__).resolve().parents[2] / "docs" / "lingo" / "recording-kit"
    doc = json.loads((kit / "script.json").read_text(encoding="utf-8"))
    parsed = script.parse(doc)
    assert [line.id for line in parsed.lines] == [f"l{i:03d}" for i in range(1, 481)]
    for start in (0, 160, 320):  # each set covers every emotion and strength evenly
        counts = Counter((line.emotion, line.intensity) for line in parsed.lines[start:start + 160])
        assert {e for e, _ in counts} == set(EMOTIONS) and set(counts.values()) <= {6, 7}
    sheet = (kit / "lines.md").read_text(encoding="utf-8")
    strength = {1: "slightly", 2: "normal", 3: "strongly"}
    for line in parsed.lines:
        assert f"| {line.id} | {line.emotion} | {strength[line.intensity]} | {line.text} |" in sheet
    held_out = {line["text"] for line in json.loads(voxcpm_lora.EVAL_SET.read_text(encoding="utf-8"))["lines"]}
    assert not held_out & {line.text for line in parsed.lines}
    assert not any(ch.isdigit() for line in parsed.lines for ch in line.text)  # numbers are spelled out
