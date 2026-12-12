"""Quality measures behind voice training and best-of-N: the Hinglish text
comparison, the model-free signal checks, DNSMOS, the gate, and blind A/B
listening."""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest

from lingo.core import db, paths
from lingo.eval import dnsmos, gate, listening, signal, text

RATE = signal.RATE


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path / "lingo")
    return tmp_path / "lingo"


def sine(freq: float, seconds: float, level: float = 0.5, rate: int = RATE) -> np.ndarray:
    t = np.arange(int(rate * seconds)) / rate
    return (level * np.sin(2 * np.pi * freq * t)).astype(np.float32)


# -- text: Hinglish written either way compares equal ------------------------------


@pytest.mark.parametrize("latin, devanagari", [
    ("programming", "प्रोग्रामिंग"),
    ("fractions", "फ्रैक्शन्स"),
    ("class", "क्लास"),
    ("ज़रूरी", "जरूरी"),  # nukta or not
])
def test_a_word_in_either_script_has_the_same_skeleton(latin, devanagari):
    assert text.skeleton(latin) == text.skeleton(devanagari)
    assert text.error_rate(latin, devanagari) == 0.0


def test_missing_and_extra_words_raise_the_error_rate():
    said = "आज हम fractions के बारे में सीखेंगे"
    assert text.error_rate(said, "आज हम फ्रैक्शन्स के बारे में सीखेंगे") == 0.0
    skipped = text.error_rate(said, "आज हम के बारे में सीखेंगे")
    assert 0.1 < skipped < 0.5
    assert text.error_rate(said, said + " " + said) >= 0.9  # a repeated line
    assert text.error_rate("", "") == 0.0 and text.error_rate("", "कुछ") == 1.0


# -- signal ---------------------------------------------------------------------------


def test_loudness_matches_the_bs1770_reference():
    # A full-scale 997 Hz sine reads -3.01 LUFS; at 0.1 that is 20 dB lower.
    assert signal.loudness_lufs(sine(997, 3, level=1.0, rate=48_000), 48_000) == pytest.approx(-3.01, abs=0.05)
    assert signal.loudness_lufs(sine(997, 3, level=0.1), RATE) == pytest.approx(-23.01, abs=0.1)
    assert signal.loudness_lufs(np.zeros(RATE * 2), RATE) == float("-inf")


@pytest.mark.parametrize("freq", [110.0, 200.0, 330.0])
def test_pitch_finds_a_steady_tone(freq):
    f0 = signal.pitch(sine(freq, 1.0))
    voiced = f0[f0 > 0]
    assert len(voiced) > 0.8 * len(f0)
    assert np.median(voiced) == pytest.approx(freq, rel=0.01)


def test_a_steady_tone_has_no_pitch_movement_and_a_glide_does():
    flat = signal.prosody(sine(200, 1.5))
    assert flat["f0_std_st"] < 0.05 and flat["f0_median_hz"] == pytest.approx(200, rel=0.01)
    t = np.arange(int(RATE * 1.5)) / RATE
    glide = 0.5 * np.sin(2 * np.pi * (150 * t + 50 * t**2))  # 150 Hz rising to 300 Hz
    moving = signal.prosody(glide.astype(np.float32))
    assert moving["f0_range_st"] > 8


def test_speech_bounds_skip_leading_and_trailing_silence():
    audio = np.concatenate([np.zeros(RATE // 2), sine(200, 1.0), np.zeros(RATE)])
    start, end = signal.speech_bounds(audio)
    assert start == pytest.approx(0.5, abs=0.03) and end == pytest.approx(1.5, abs=0.03)
    assert signal.speech_bounds(np.zeros(RATE)) is None


def test_clipping_is_the_share_of_full_scale_samples():
    audio = np.clip(sine(200, 1.0, level=2.0), -1, 1)
    assert signal.clipped_fraction(audio) > 0.3
    assert signal.clipped_fraction(sine(200, 1.0)) == 0.0


def test_prosody_match_is_one_on_target_and_falls_with_distance():
    targets = signal.prosody_targets({"excited": [
        {"f0_std_st": 3.0, "f0_range_st": 10.0, "energy_std_db": 6.0},
        {"f0_std_st": 3.0, "f0_range_st": 10.0, "energy_std_db": 6.0},
    ]})
    target = targets["excited"]
    on = {"f0_std_st": 3.0, "f0_range_st": 10.0, "energy_std_db": 6.0}
    assert signal.prosody_match(on, target) == 1.0
    # The spread is floored, so one feature 1 floor away scores exp(-1/2) on it.
    off = {**on, "f0_std_st": 3.5}
    assert signal.prosody_match(off, target) == pytest.approx((2 + math.exp(-0.5)) / 3, abs=1e-4)
    flat = {"f0_std_st": 0.2, "f0_range_st": 1.0, "energy_std_db": 1.0}
    assert signal.prosody_match(flat, target) < 0.01
    assert signal.prosody_match(on, None) is None


# -- DNSMOS: only the pinned file is installed --------------------------------------------


def test_dnsmos_installs_only_the_pinned_bytes(monkeypatch):
    good = b"onnx model bytes"
    monkeypatch.setattr(dnsmos, "SIZE", len(good))
    monkeypatch.setattr(dnsmos, "SHA256", hashlib.sha256(good).hexdigest())
    fetched: list[str] = []

    with pytest.raises(ValueError, match="does not match"):
        dnsmos.install(fetch=lambda url: b"x" * len(good))
    assert not dnsmos.model_path().exists() and not dnsmos.installed()

    def fetch(url):
        fetched.append(url)
        return good

    path = dnsmos.install(fetch=fetch)
    assert path.read_bytes() == good and dnsmos.installed()
    assert fetched == [dnsmos.URL] and dnsmos.COMMIT in dnsmos.URL
    dnsmos.install(fetch=fetch)  # already there: nothing fetched
    assert len(fetched) == 1


def test_dnsmos_scores_nine_second_windows_with_the_calibration(monkeypatch):
    class Session:
        calls: list[int] = []

        def run(self, _, feeds):
            Session.calls.append(feeds["input_1"].shape[1])
            return [np.array([[3.0, 4.0, 3.5]], dtype=np.float32)]

    monkeypatch.setattr(dnsmos, "_session", Session())
    result = dnsmos.score(sine(200, 20.0))
    assert len(Session.calls) == 11 and set(Session.calls) == {int(dnsmos.WINDOW_S * RATE)}
    assert result == {"sig": round(float(dnsmos._P_SIG(3.0)), 3), "bak": round(float(dnsmos._P_BAK(4.0)), 3),
                      "ovrl": round(float(dnsmos._P_OVR(3.5)), 3)}
    Session.calls.clear()
    # Short clips are doubled until they fill a window, as dnsmos_local.py does: 2 s -> 16 s.
    dnsmos.score(sine(200, 2.0))
    assert len(Session.calls) == 7
    monkeypatch.setattr(dnsmos, "_session", None)
    with pytest.raises(dnsmos.NotInstalled):
        dnsmos.score(sine(200, 2.0))


# -- the gate ------------------------------------------------------------------------------


def take(cer=0.05, sane=True, sim=0.8, ovrl=3.5, prosody=0.7, emotion="neutral"):
    return {"cer": cer, "sane": sane, "sim": sim, "dnsmos": {"ovrl": ovrl}, "prosody_match": prosody,
            "emotion": emotion}


def test_summary_averages_takes_and_counts_failures():
    s = gate.summary([take(cer=0.1, emotion="excited"), take(cer=0.3, sane=False, prosody=None)])
    assert s["n"] == 2 and s["cer"] == 0.2 and s["fail_rate"] == 0.5
    assert s["sim"] == 0.8 and s["ovrl"] == 3.5 and s["prosody"] == 0.7
    assert s["per_emotion"] == {"excited": {"cer": 0.1, "prosody": 0.7}, "neutral": {"cer": 0.3, "prosody": None}}
    assert gate.summary([]) == {"n": 0}


def test_compare_allows_small_losses_and_names_the_measures_that_got_worse():
    base = gate.summary([take() for _ in range(4)])
    assert gate.compare(gate.summary([take(cer=0.06, sim=0.795) for _ in range(4)]), base)["passed"]
    worse = gate.compare(gate.summary([take(cer=0.2, ovrl=3.0) for _ in range(4)]), base)
    assert not worse["passed"]
    assert [r.split()[0] for r in worse["reasons"]] == ["cer", "ovrl"]
    # A measure missing on either side is not judged.
    assert gate.compare({"cer": 0.05}, {"sim": 0.9})["passed"]


def test_rank_puts_words_first():
    clear = gate.summary([take(cer=0.02, sim=0.7)])
    garbled = gate.summary([take(cer=0.2, sim=0.9)])
    assert gate.rank(clear) > gate.rank(garbled)


def test_advantages_are_normalised_within_the_group():
    group = [take(cer=0.0), take(cer=0.5, sane=False), take(cer=0.1)]
    adv = gate.advantages(group)
    assert adv[0] > adv[2] > adv[1]
    assert abs(sum(adv)) < 1e-4
    assert gate.advantages([take(), take()]) == [0.0, 0.0]  # identical takes teach nothing


def test_best_take_prefers_sane_then_clear_words_then_the_rest():
    takes = [take(cer=0.0, sane=False), take(cer=0.1, prosody=0.9), take(cer=0.1, prosody=0.2),
             take(cer=0.05, prosody=0.1)]
    assert gate.best_take(takes) == 3
    assert gate.best_take(takes[:3]) == 1


# -- blind A/B listening --------------------------------------------------------------------


def _pairs(folder, ids=("l01", "l02")):
    for side in ("before", "after"):
        (folder / "listening" / side).mkdir(parents=True)
        for pair in ids:
            (folder / "listening" / side / f"{pair}.wav").write_bytes(side.encode())


def test_db_has_the_listening_tables():
    with db.connect() as conn:
        names = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        version = conn.execute("PRAGMA user_version").fetchone()[0]
    assert {"listening_sessions", "listening_votes"} <= names and version == db.SCHEMA_VERSION >= 4


def test_slots_are_shuffled_and_votes_land_on_the_right_side(tmp_path):
    _pairs(tmp_path)
    session = listening.start("voxcpm2-lora/t/v002", tmp_path)
    assert sorted(session["pairs"]) == ["l01", "l02"]
    for pair in session["pairs"]:
        a = listening.audio(tmp_path, session["session_id"], pair, "a").read_bytes()
        b = listening.audio(tmp_path, session["session_id"], pair, "b").read_bytes()
        assert {a, b} == {b"before", b"after"}
        listening.vote("voxcpm2-lora/t/v002", session["session_id"], pair, "a" if a == b"after" else "b")
    verdict = listening.verdict("voxcpm2-lora/t/v002")
    assert verdict["after"] == 2 and verdict["before"] == 0 and verdict["preference_after"] == 1.0
    assert not verdict["passed"] and not verdict["enough_votes"]  # too few votes yet


def test_a_revote_replaces_the_earlier_one_and_bad_votes_are_refused(tmp_path):
    _pairs(tmp_path, ids=("l01",))
    sid = listening.start("x/t/v001", tmp_path)["session_id"]
    listening.vote("x/t/v001", sid, "l01", "a")
    listening.vote("x/t/v001", sid, "l01", "same")
    assert listening.verdict("x/t/v001")["votes"] == 1 and listening.verdict("x/t/v001")["same"] == 1
    for args in [("x/t/v001", sid, "l01", "maybe"), ("x/t/v001", sid, "l99", "a"),
                 ("x/t/v009", sid, "l01", "a"), ("x/t/v001", "nope", "l01", "a")]:
        with pytest.raises(listening.InvalidVote):
            listening.vote(*args)
    with pytest.raises(listening.InvalidVote):
        listening.audio(tmp_path, sid, "l01", "c")


def test_a_verdict_needs_enough_votes_and_a_preference(tmp_path, monkeypatch):
    ids = tuple(f"l{i:02d}" for i in range(listening.MIN_VOTES))
    _pairs(tmp_path, ids=ids)
    sid = listening.start("x/t/v001", tmp_path)["session_id"]
    for index, pair in enumerate(ids):
        a = listening.audio(tmp_path, sid, pair, "a").read_bytes()
        prefers_after = index % 4 != 0  # 12 of 16 for "after"
        listening.vote("x/t/v001", sid, pair, "a" if (a == b"after") == prefers_after else "b")
    verdict = listening.verdict("x/t/v001")
    assert verdict["votes"] == listening.MIN_VOTES and verdict["preference_after"] == 0.75 and verdict["passed"]


def test_no_pairs_no_session(tmp_path):
    with pytest.raises(listening.InvalidVote):
        listening.start("x/t/v001", tmp_path)


def test_a_file_by_file_model_is_present_when_its_weights_are(monkeypatch):
    """The app's diarization install fetches only WeSpeaker's weights, not its README."""
    import huggingface_hub

    from lingo.eval import scorers
    from services import hf_revisions

    asked: list[tuple] = []

    def file_download(repo, filename, **kwargs):
        asked.append(("file", repo, filename))
        return "/cache/" + filename

    def snapshot(repo, **kwargs):
        asked.append(("snapshot", repo))
        raise OSError("incomplete snapshot")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", file_download)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    monkeypatch.setattr(hf_revisions, "installed_revision", lambda repo, cache: "abc")
    assert scorers._present(scorers.SPEAKER_REPO) is True
    assert scorers._present(scorers.WHISPER_REPO) is False
    assert asked == [("file", scorers.SPEAKER_REPO, "pytorch_model.bin"), ("snapshot", scorers.WHISPER_REPO)]


# ── Scorers.score: the word check ────────────────────────────────────────────

class _FakeWhisper:
    """Answers per language, like Whisper told (or not told) the language."""

    def __init__(self, by_language: dict):
        self.by_language = by_language
        self.asked: list = []

    def transcribe(self, audio, language=None, **_kwargs):
        from types import SimpleNamespace

        self.asked.append(language)
        return [SimpleNamespace(text=self.by_language.get(language, ""))], None


def _scored(tmp_path, spoken: str, by_language: dict):
    import soundfile as sf

    from lingo.eval import scorers
    from services.text_normalization import normalize_text

    rate = 16_000
    t = np.arange(int(2.0 * rate)) / rate
    path = tmp_path / "take.wav"
    sf.write(path, (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32), rate)
    scorer = scorers.Scorers(normalize_text)
    scorer._whisper = _FakeWhisper(by_language)
    return scorer.score(path, spoken, quality=False), scorer._whisper.asked


def test_a_dotted_clock_time_matches_the_text(tmp_path):
    result, asked = _scored(tmp_path, "हर class साढ़े चार बजे शुरू होगी।",
                            {"hi": "हर क्लास 4.30 बजे शुरू होगी"})
    assert result["cer"] <= 0.1 and asked == ["hi"]


def test_an_english_phrase_whisper_dropped_gets_a_second_opinion(tmp_path):
    spoken = "Never delete a file without a backup, ये बात हमेशा याद रखना।"
    result, asked = _scored(tmp_path, spoken, {
        "hi": "ये बात हमेशा याद रखना",
        None: "Never delete a file without a backup. Yeh baat hamesha yaad rakhna.",
    })
    assert asked == ["hi", None]
    assert result["cer"] < 0.35 and result["transcript_language"] == "auto"
    assert "words" not in result["problems"]


def test_a_garbled_word_gets_no_second_opinion(tmp_path):
    """Same length, wrong sounds: a romanised retry ("Sambaya") could pass it."""
    result, asked = _scored(tmp_path, "समझ आया?", {"hi": "संबया", None: "Sambaya", "en": "Some buyer"})
    assert asked == ["hi"]
    assert "words" in result["problems"] and "transcript_language" not in result


def test_a_dropped_phrase_that_no_retry_finds_still_fails(tmp_path):
    spoken = "Never delete a file without a backup, ये बात हमेशा याद रखना।"
    result, asked = _scored(tmp_path, spoken, {"hi": "ये बात हमेशा याद रखना", None: "ये बात हमेशा याद रखना",
                                               "en": "Yeh baat hamesha yaad rakhna"})
    assert asked == ["hi", None, "en"]
    assert "words" in result["problems"]
