"""Track 4: from a recording day's files to a processed take (demo recording day)."""

from __future__ import annotations

import csv
import json
import os
import shutil
import time

import numpy as np
import pytest

from lingo.data import demo, face, ingest, library, media, process, sync
from lingo.data.__main__ import main
from lingo.validate import check, sample

RATE = 16_000
SESSION = f"ses_20261215_{sample.SPEAKER.replace('_', '')}"


# ── Sync on synthetic sound (no files) ───────────────────────────────────────

def _scene(seed=1, seconds=30.0, clap=2.0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    x = rng.normal(0, 0.002, len(t))
    for start in np.arange(4, seconds - 1.2, 1.7):
        inside = (t >= start) & (t < start + 1.1)
        envelope = np.sin(np.pi * (t[inside] - start) / 1.1)
        f0 = 140 + 40 * rng.random()
        x[inside] += 0.2 * envelope * sum(np.sin(2 * np.pi * f0 * k * t[inside] + rng.random()) / k for k in range(1, 8))
    i = int(clap * RATE)
    x[i:i + 480] += rng.normal(0, 0.8, 480) * np.exp(-np.arange(480) / 80)
    return x.astype(np.float32)


def _shift(audio, offset, seed=9):
    rng = np.random.default_rng(seed)
    n = int(round(abs(offset) * RATE))
    moved = np.concatenate([rng.normal(0, 0.002, n), audio]) if offset > 0 else audio[n:]
    return (0.5 * moved + rng.normal(0, 0.003, len(moved))).astype(np.float32)


@pytest.mark.parametrize("offset", [1.0873, -0.412, 0.0, 3.5])
def test_align_finds_the_offset_to_a_fraction_of_a_millisecond(offset):
    result = sync.align(_scene(), _shift(_scene(), offset))
    assert abs(result.offset_s - offset) < 0.0005 and result.match > 0.9


def test_clock_drift_becomes_the_sync_error():
    from scipy.signal import resample

    reference = _scene()
    device = np.concatenate([np.zeros(RATE), reference])
    device = resample(device, int(len(device) * (1 + 50e-6))).astype(np.float32)
    result = sync.align(reference, device)
    assert result.drift_ms == pytest.approx(50e-6 * (len(reference) / RATE - 3.5) * 1000, abs=0.3)


def test_no_clap_and_wrong_recordings_are_refused():
    quiet = np.random.default_rng(0).normal(0, 0.01, RATE * 10).astype(np.float32)
    with pytest.raises(sync.SyncError, match="No clap"):
        sync.clap_time(quiet, RATE)
    with pytest.raises(sync.SyncError, match="don't match"):
        sync.align(_scene(1), _scene(2))


def test_timecode_is_read_with_an_unpadded_frame_field():
    assert media._TIMECODE.search("timecode        : 10:31:04:0").groups() == ("10", "31", "04", "0")


def test_line_ids_and_ranges():
    assert ingest.parse_lines("l01-l03, l07") == ["l01", "l02", "l03", "l07"]
    assert ingest.parse_lines("l001 l002") == ["l001", "l002"]
    with pytest.raises(ValueError):
        ingest.parse_lines("line1")


# ── The demo recording day, end to end ───────────────────────────────────────

@pytest.fixture(scope="module")
def day(tmp_path_factory):
    try:
        media.ffmpeg()
    except media.MediaError:
        pytest.skip("needs ffmpeg")
    folder = tmp_path_factory.mktemp("day")
    built = demo.build(folder / "dump", folder / "root")
    return folder, built


def _fresh(day, tmp_path):
    folder, _ = day
    dump, root = tmp_path / "dump", tmp_path / "root"
    shutil.copytree(folder / "dump", dump)
    shutil.copytree(folder / "root", root)
    return dump, root


def _take(root, take="tk_0001"):
    return root / "sessions" / SESSION / "takes" / take


def test_sheet_pairs_files_by_sound_whatever_their_clocks(day, tmp_path):
    dump, _ = _fresh(day, tmp_path)
    for camera in ("cam_a", "cam_c"):  # take 2's files now look older than take 1's
        os.utime(dump / camera / "C0001.mp4", (time.time(), time.time()))
        os.utime(dump / camera / "C0002.mp4", (time.time() - 9999, time.time() - 9999))
    result = ingest.sheet(dump)
    assert result["takes"] == 2 and result["warnings"] == []
    with (dump / ingest.SHEET).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for number, row in enumerate(rows, start=1):
        assert row["mic"] == f"mic/MIC_{number:03d}.wav"
        assert row["face_csv"] == f"iphone/take_{number}.csv" and row["face_video"] == f"iphone/take_{number}.mov"
        assert {row[c] for c in ("cam_a", "cam_b", "cam_c")} == {f"{c}/C{number:04d}.mp4" for c in ("cam_a", "cam_b", "cam_c")}
    with pytest.raises(ingest.DumpError, match="already exists"):
        ingest.sheet(dump)


def test_a_stray_file_is_left_out_with_a_warning(day, tmp_path):
    dump, _ = _fresh(day, tmp_path)
    shutil.copyfile(dump / "calibration" / "cam_a.mp4", dump / "cam_b" / "C0099.mp4")
    result = ingest.sheet(dump)
    assert any("C0099.mp4" in w for w in result["warnings"])


def test_import_copies_checks_and_is_safe_to_repeat(day, tmp_path):
    dump, root = _fresh(day, tmp_path)
    ingest.sheet(dump)
    with pytest.raises(ingest.DumpError, match="script \\(empty\\)"):
        ingest.import_dump(dump, root)
    demo.fill_sheet(dump)
    result = ingest.import_dump(dump, root)
    assert result == {"session": SESSION, "created": ["tk_0001", "tk_0002"], "skipped": []}
    take = json.loads((_take(root) / "take.json").read_text(encoding="utf-8"))
    assert take["status"] == "recorded" and take["lines"] == ["l01", "l02", "l03"]
    assert set(take["checksums"]) == {"raw/audio_mic.wav", "raw/face_iphone.csv", "raw/face_iphone.mov",
                                      "raw/cam_a.mp4", "raw/cam_b.mp4", "raw/cam_c.mp4"}
    assert (_take(root).parent.parent / "calibration" / "cam_a.mp4").is_file()
    assert (dump / "mic" / "MIC_001.wav").is_file()  # originals stay
    again = ingest.import_dump(dump, root)
    assert again["created"] == [] and [s["already"] for s in again["skipped"]] == ["tk_0001", "tk_0002"]


@pytest.mark.parametrize("change, message", [
    (lambda dump, root: _edit_json(dump / ingest.SESSION, id="ses_20261216_spk001"), "the id must be"),
    (lambda dump, root: shutil.rmtree(root / "speakers"), "signed consent"),
    (lambda dump, root: _edit_sheet(dump, lines="l01 l09"), "l09 are not in"),
    (lambda dump, root: (dump / "cam_b" / "C0001.mp4").unlink(), "missing cam_b/C0001.mp4"),
])
def test_import_refuses_with_every_reason_and_imports_nothing(day, tmp_path, change, message):
    dump, root = _fresh(day, tmp_path)
    ingest.sheet(dump)
    demo.fill_sheet(dump)
    change(dump, root)
    with pytest.raises(ingest.DumpError) as caught:
        ingest.import_dump(dump, root)
    assert any(message in p for p in caught.value.problems), caught.value.problems
    assert not (root / "sessions" / SESSION / "takes").exists()


def _edit_json(path, **changes):
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc.update(changes)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _edit_sheet(dump, **changes):
    path = dump / ingest.SHEET
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows[0].update(changes)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ingest.COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def imported(day, tmp_path):
    dump, root = _fresh(day, tmp_path)
    ingest.sheet(dump)
    demo.fill_sheet(dump)
    ingest.import_dump(dump, root)
    return root


def test_processing_syncs_every_device_and_imports_the_face(imported):
    result = process.process(imported)
    assert result["failed"] == [] and [p["take"] for p in result["processed"]] == ["tk_0001", "tk_0002"]
    for done, truth in zip(result["processed"], demo.TRUTH):
        expected = {c: truth[c] for c in ("cam_a", "cam_b", "cam_c")}
        expected["face_csv"] = truth["face_video"] - truth["csv_after_video"]
        assert done["sync"] == pytest.approx(expected, abs=0.001)
        assert done["max_error_ms"] < 16
    doc = json.loads((_take(imported) / "take.json").read_text(encoding="utf-8"))
    assert doc["status"] == "processed" and "assumed" not in doc["sync"]
    built = json.loads((_take(imported) / "derived" / "face.json").read_text(encoding="utf-8"))
    frames = np.asarray(built["frames"])
    times = np.arange(len(frames)) / 60
    expected = np.stack([demo.face_value(times, c) for c in range(frames.shape[1])], axis=1)
    assert np.abs(frames - expected).max() < 0.01  # the dropped CSV rows are bridged
    assert len(frames) == round(demo.SECONDS * 60) and built["capture"]["angle_unit_in_csv"] == "radians"
    data, _ = check.validate(imported, measure=True, verify_raw=True)
    assert data.report.problems == []
    assert process.process(imported)["processed"] == []  # nothing left in "recorded"


def test_segments_follow_the_transcript_when_processed_again(imported):
    process.process(imported)
    transcript = {"format": "lingo.transcript/1", "language": "hi-en", "sentences": [
        {"id": "l01", "start": 2.5, "end": 3.6, "text": "a", "spoken": "a", "words": [{"w": "a", "start": 2.5, "end": 3.6}]},
        {"id": "l02", "start": 4.1, "end": 5.2, "text": "b", "spoken": "b", "words": [{"w": "b", "start": 4.1, "end": 5.2}]}]}
    (_take(imported) / "derived" / "transcript.json").write_text(json.dumps(transcript), encoding="utf-8")
    result = process.process(imported, ("tk_0001",))
    assert "segments" in result["processed"][0]["steps"]
    import soundfile as sf

    first = sf.info(str(_take(imported) / "derived" / "segments" / "l01.wav"))
    assert first.duration == pytest.approx(1.1 + 2 * 0.05, abs=0.01) and first.subtype == "PCM_24"


def test_a_device_that_did_not_record_the_take_fails_that_take_only(imported):
    shutil.copyfile(_take(imported, "tk_0002") / "raw" / "cam_c.mp4", _take(imported) / "raw" / "cam_c.mp4")
    result = process.process(imported)
    assert [f["take"] for f in result["failed"]] == ["tk_0001"] and "cam_c" in result["failed"][0]["reason"]
    assert [p["take"] for p in result["processed"]] == ["tk_0002"]
    assert json.loads((_take(imported) / "take.json").read_text(encoding="utf-8"))["status"] == "recorded"


def test_face_csv_needs_arkit_columns(tmp_path):
    path = tmp_path / "face.csv"
    path.write_text("Timecode,BlendshapeCount,JawOpen\n00:00:00:00.000,1,0.1\n", encoding="utf-8")
    with pytest.raises(face.FaceImportError, match="ARKit mode"):
        face.read_csv(path)


# ── Gesture library ──────────────────────────────────────────────────────────

def test_library_cuts_approved_gestures_once(tmp_path):
    root = sample.build(tmp_path / "lingo-data")
    shutil.rmtree(root / "library")
    assert library.cut(root)["added"] == []  # not approved yet
    check.approve(root, sample.TAKE, "rev_01")
    result = library.cut(root)
    assert result == {"added": ["g_000001"], "clips": 1}
    index = json.loads((root / "library" / "gestures" / "index.json").read_text(encoding="utf-8"))
    clip = index["clips"][0]
    assert clip["type"] == "pointing" and clip["target"] == "viewer" and clip["emotion"] == "questioning"
    assert clip["source"] == {"take": sample.TAKE, "start": 1.2, "end": 1.8}
    assert library.cut(root)["added"] == []
    data, _ = check.validate(root)
    assert not [p for p in data.report.problems if p.code.startswith("library.")]


# ── Command line ─────────────────────────────────────────────────────────────

def test_command_line_day(day, tmp_path, capsys):
    dump, root = _fresh(day, tmp_path)
    assert main(["sheet", str(dump)]) == 0
    assert main(["import", str(dump), str(root)]) == 1  # scripts and lines not filled in yet
    demo.fill_sheet(dump)
    assert main(["import", str(dump), str(root)]) == 0
    assert main(["process", str(root)]) == 0
    assert main(["library", str(root)]) == 0
    out = capsys.readouterr().out
    assert "Nothing was imported" in out and "imported tk_0001, tk_0002" in out and "tk_0002: processed" in out
