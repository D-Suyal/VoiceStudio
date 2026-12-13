"""Track 5: data validation on the synthetic sample folder, good and broken."""

from __future__ import annotations

import datetime as dt
import json
import os
import stat

import pytest

from lingo.core import paths
from lingo.validate import check, coverage, crosscheck, labels, manifests, quality, sample, withdrawal
from lingo.validate.__main__ import main
from lingo.validate.layout import open_root

TODAY = dt.date(2026, 12, 20)


@pytest.fixture
def root(tmp_path):
    return sample.build(tmp_path / "lingo-data")


def _take(root):
    return root / "sessions" / sample.SESSION / "takes" / sample.TAKE


def _status(root) -> str:
    return json.loads((_take(root) / "take.json").read_text(encoding="utf-8"))["status"]


# ── The sample and every breakage ────────────────────────────────────────────

def test_the_good_sample_passes_everything(root):
    data, extra = check.validate(root, measure=True)
    assert data.report.problems == []
    assert extra["labels"]["emotion_kappa"] == 1.0 and extra["labels"]["double_labelled_pct"] == 100.0
    assert len(data.takes) == 1 and set(data.speakers) == {sample.SPEAKER}


@pytest.mark.parametrize("name", sorted(sample.BREAKAGES))
def test_every_breakage_is_caught_with_a_clear_error(tmp_path, name):
    broken = sample.build_broken(tmp_path / "lingo-data", name)
    data, _ = check.validate(broken, measure=True, verify_raw=True)
    expected = sample.BREAKAGES[name][1]
    found = [p for p in data.report.problems if p.code == expected]
    assert found, f"{name}: expected {expected}, got {sorted(data.report.codes())}"
    assert all(p.severity == "error" and len(p.message) > 15 for p in found)


def test_raw_files_are_rehashed_only_when_asked(tmp_path):
    broken = sample.build_broken(tmp_path / "lingo-data", "raw_edited")
    assert "raw.changed" not in check.validate(broken)[0].report.codes()
    assert "raw.changed" in check.validate(broken, verify_raw=True)[0].report.codes()


def test_problems_name_the_file(tmp_path):
    broken = sample.build_broken(tmp_path / "lingo-data", "emotion_unknown")
    data, _ = check.validate(broken)
    problem = next(p for p in data.report.problems if p.code == "emotion.unknown")
    assert problem.where == f"sessions/{sample.SESSION}/takes/{sample.TAKE}/derived/emotion.json"
    assert "angry" in problem.message and "emotions.v1" in problem.message


def test_a_missing_data_folder_is_reported(tmp_path):
    data, _ = check.validate(tmp_path / "nothing")
    assert data.report.codes() == {"root.missing"}


def test_raw_face_gaps_count_missing_frames(root):
    csv_path = _take(root) / "raw" / "face_iphone.csv"
    rows = csv_path.read_text(encoding="utf-8").splitlines()
    csv_path.write_text("\n".join(rows[:50] + rows[55:]) + "\n", encoding="utf-8")
    assert quality.raw_face_gaps(csv_path) == (175, 5)


def test_bvh_parser_reads_the_sample(root):
    bvh = crosscheck.parse_bvh(_take(root) / "derived" / "body.bvh")
    assert len(bvh["joints"]) == 44 and bvh["frames"] == 90 and set(bvh["rows"]) == {bvh["channels"]}


# ── Approval ─────────────────────────────────────────────────────────────────

def test_approving_a_good_take_writes_review_qc_and_status(root):
    result = check.approve(root, sample.TAKE, "rev_01", "Looks right.", today=TODAY)
    assert result["status"] == "approved" and _status(root) == "approved"
    review = json.loads((_take(root) / "review.json").read_text(encoding="utf-8"))
    assert review == {"reviewer": "rev_01", "date": "2026-12-20", "decision": "approved", "notes": "Looks right."}
    assert json.loads((_take(root) / "derived" / "qc.json").read_text(encoding="utf-8"))["pass"] is True
    data, _ = check.validate(root)
    assert data.report.ok


@pytest.mark.parametrize("name", ["consent_scope", "face_frozen", "emotion_unreviewed", "raw_edited"])
def test_a_take_with_a_problem_is_not_approved(tmp_path, name):
    broken = sample.build_broken(tmp_path / "lingo-data", name)
    with pytest.raises(check.NotApprovable) as caught:
        check.approve(broken, sample.TAKE, "rev_01", today=TODAY)
    assert sample.BREAKAGES[name][1] in {p.code for p in caught.value.problems}
    assert _status(broken) == "labelled" and not (_take(broken) / "review.json").exists()


def test_only_labelled_takes_can_be_approved(root):
    path = _take(root) / "take.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["status"] = "processed"
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(check.NotApprovable) as caught:
        check.approve(root, sample.TAKE, "rev_01")
    assert "approval.status" in {p.code for p in caught.value.problems}


def test_reject_needs_a_reason_and_unknown_takes_are_refused(root):
    with pytest.raises(ValueError):
        check.reject(root, sample.TAKE, "rev_01", "  ")
    assert check.reject(root, sample.TAKE, "rev_01", "Too much echo.", today=TODAY)["status"] == "rejected"
    assert _status(root) == "rejected"
    with pytest.raises(check.UnknownTake):
        check.approve(root, "tk_9999", "rev_01")


def test_an_approved_take_that_breaks_later_is_reported(root):
    check.approve(root, sample.TAKE, "rev_01", today=TODAY)
    sample.BREAKAGES["consent_withdrawn"][0](root)
    data, _ = check.validate(root)
    assert "consent.withdrawn_take" in {p.code for p in data.report.errors}


# ── Manifests ────────────────────────────────────────────────────────────────

def test_no_manifest_without_approved_takes(root):
    with pytest.raises(manifests.ManifestError, match="No approved takes"):
        manifests.build(root)


def test_manifest_is_built_frozen_and_verifiable(root):
    check.approve(root, sample.TAKE, "rev_01", today=TODAY)
    built = manifests.build(root)
    assert built["version"] == "v001" and built["takes"] == [sample.TAKE]
    assert built["counts"] == {"tts": 3, "face": 1, "gesture": 1, "emotion_text": 3}
    folder = root / "manifests" / "v001"
    tts = [json.loads(line) for line in (folder / "tts.jsonl").read_text(encoding="utf-8").splitlines()]
    assert tts[0]["audio"].endswith("derived/segments/l01.wav") and tts[0]["emotion"] == "explaining"
    assert {row["split"] for row in tts} == {json.loads((folder / "splits.json").read_text())["takes"][sample.TAKE]}
    text = [json.loads(line) for line in (folder / "emotion_text.jsonl").read_text(encoding="utf-8").splitlines()]
    assert text[1]["previous"] == sample.LINES[0]["text"] and text[0]["previous"] == ""
    assert not os.stat(folder / "tts.jsonl").st_mode & stat.S_IWRITE
    assert manifests.verify(root, "v001")["usable"] is True
    assert manifests.reference(root, "v001") == {"manifest_version": "v001", "content_hash": built["content_hash"]}
    assert manifests.build(root)["version"] == "v002"


def test_changed_data_makes_a_manifest_unusable(root):
    check.approve(root, sample.TAKE, "rev_01", today=TODAY)
    manifests.build(root)
    face = _take(root) / "derived" / "face.json"
    face.write_text(face.read_text(encoding="utf-8").replace("0.3", "0.31", 1), encoding="utf-8")
    result = manifests.verify(root, "v001")
    assert result["usable"] is False and result["changed_data"] == [
        f"sessions/{sample.SESSION}/takes/{sample.TAKE}/derived/face.json"]
    with pytest.raises(manifests.ManifestError):
        manifests.reference(root, "v001")


def test_the_sample_can_be_rebuilt_over_a_frozen_manifest(root):
    check.approve(root, sample.TAKE, "rev_01", today=TODAY)
    manifests.build(root)
    assert not (sample.build(root) / "manifests").exists()


def test_held_out_scripts_go_to_test(root):
    check.approve(root, sample.TAKE, "rev_01", today=TODAY)
    built = manifests.build(root, held_out_scripts=(sample.SCRIPT,))
    assert built["splits"]["test"] == 1
    with pytest.raises(manifests.ManifestError, match="Unknown held-out"):
        manifests.build(root, held_out_scripts=("scr_9999",))


def test_a_manifest_is_refused_when_an_approved_take_no_longer_passes(root):
    check.approve(root, sample.TAKE, "rev_01", today=TODAY)
    sample.BREAKAGES["consent_withdrawn"][0](root)
    with pytest.raises(manifests.ManifestError, match="no longer pass"):
        manifests.build(root)


# ── Labels and coverage ──────────────────────────────────────────────────────

def test_cohen_kappa():
    assert labels.cohen_kappa([]) is None
    assert labels.cohen_kappa([("a", "a"), ("b", "b")]) == 1.0
    assert labels.cohen_kappa([("a", "b"), ("b", "a")]) == -1.0
    assert labels.cohen_kappa([("a", "a"), ("a", "b"), ("b", "b"), ("b", "b")]) == 0.5


def test_labeller_disagreement_is_flagged(root):
    relabel = _take(root) / "derived" / "emotion.relabel.json"
    doc = json.loads(relabel.read_text(encoding="utf-8"))
    doc["segments"][0]["emotion"] = "serious"
    doc["segments"][1]["emotion"] = "praising"
    relabel.write_text(json.dumps(doc), encoding="utf-8")
    data, extra = check.validate(root)
    assert extra["labels"]["emotion_kappa"] < labels.KAPPA_TARGET
    assert len(extra["labels"]["disagreements"]) == 2
    assert "labels.kappa" in {p.code for p in data.report.warnings}


def test_coverage_counts_approved_takes_against_targets(root):
    before = coverage.report(open_root(root))
    assert before["all"]["emotions"]["explaining"] == pytest.approx(0.7 / 60, abs=0.01)
    assert before["approved"]["emotions"] == {} and not before["complete"]
    check.approve(root, sample.TAKE, "rev_01", today=TODAY)
    after = coverage.report(open_root(root), "pilot")
    assert after["approved"]["speakers"][sample.SPEAKER]["minutes"] == pytest.approx(0.05, abs=0.001)
    assert after["approved"]["gestures"]["pointing"]["segments"] == 1
    assert any(g["what"] == "minutes" for g in after["gaps"])
    text = coverage.markdown(after)
    assert "| explaining |" in text and "## Still missing" in text


# ── Withdrawal ───────────────────────────────────────────────────────────────

def test_withdrawal_plans_then_removes_and_marks_manifests(root, tmp_path, monkeypatch):
    models = tmp_path / "models"
    card = models / "lingo-face" / "v1" / "model_card.json"
    card.parent.mkdir(parents=True)
    monkeypatch.setattr(paths, "models_dir", lambda: models)
    check.approve(root, sample.TAKE, "rev_01", today=TODAY)
    manifests.build(root)
    card.write_text(json.dumps({"data": {"manifest_version": "v001"}}), encoding="utf-8")

    planned = withdrawal.withdraw(root, sample.SPEAKER)
    assert planned["done"] is False and planned["takes"] == [sample.TAKE]
    assert planned["manifests"] == ["v001"] and planned["library_clips"] == ["g_000001"]
    assert planned["models_to_retrain"] == [{"card": str(card), "manifest_version": "v001"}]
    assert (root / "sessions" / sample.SESSION).is_dir()

    done = withdrawal.withdraw(root, sample.SPEAKER, confirm=True, today=TODAY)
    assert done["done"] is True and not (root / "sessions" / sample.SESSION).exists()
    assert not (root / "library" / "gestures" / "g_000001.bvh").exists()
    assert json.loads((root / "library" / "gestures" / "index.json").read_text(encoding="utf-8"))["clips"] == []
    assert manifests.verify(root, "v001")["withdrawn"]["speaker"] == sample.SPEAKER
    speaker = json.loads((root / "speakers" / sample.SPEAKER / "speaker.json").read_text(encoding="utf-8"))
    assert speaker["consent"]["withdrawn"] == "2026-12-20"
    record = json.loads((root / withdrawal.RECORD).read_text(encoding="utf-8"))
    assert record[0]["speaker"] == sample.SPEAKER and record[0]["takes_removed"] == 1
    data, _ = check.validate(root)
    assert "consent.withdrawn" in {p.code for p in data.report.warnings}
    with pytest.raises(withdrawal.WithdrawalError):
        withdrawal.plan(root, "spk_999")


# ── Command line ─────────────────────────────────────────────────────────────

def test_command_line_end_to_end(tmp_path, capsys):
    folder = tmp_path / "data"
    assert main(["sample", str(folder)]) == 0
    assert main(["check", str(folder), "--measure"]) == 0
    assert main(["qc", str(folder)]) == 0
    assert main(["approve", str(folder), sample.TAKE, "--reviewer", "rev_01"]) == 0
    assert main(["manifest", str(folder)]) == 0
    assert main(["verify", str(folder), "v001"]) == 0
    assert main(["coverage", str(folder)]) == 0
    assert main(["withdraw", str(folder), sample.SPEAKER]) == 0
    out = capsys.readouterr().out
    assert "v001: 1 takes" in out and "Nothing was deleted" in out
    broken = tmp_path / "broken"
    assert main(["sample", str(broken), "--break", "consent_scope"]) == 0
    assert main(["check", str(broken)]) == 1
    assert main(["approve", str(broken), sample.TAKE, "--reviewer", "rev_01"]) == 1
    assert "consent.scope" in capsys.readouterr().out


# ── HTTP ─────────────────────────────────────────────────────────────────────

def _client():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from api.routers import lingo as lingo_router

    app = FastAPI()
    app.include_router(lingo_router.router)
    return TestClient(app, client=("127.0.0.1", 5000))


def test_http_check_approve_manifest_withdraw(tmp_path):
    root = str(sample.build(tmp_path / "lingo-data"))
    client = _client()
    checked = client.post("/lingo/data/check", json={"root": root, "measure": True}).json()
    assert checked["ok"] is True and checked["takes"] == 1 and checked["statuses"] == {"labelled": 1}
    assert client.post("/lingo/data/qc", json={"root": root}).json()["takes"][sample.TAKE]["pass"] is True
    assert client.post("/lingo/data/coverage", json={"root": root}).json()["phase"] == "pilot"
    approved = client.post(f"/lingo/data/takes/{sample.TAKE}/approve", json={"root": root, "reviewer": "rev_01"})
    assert approved.status_code == 200 and approved.json()["status"] == "approved"
    built = client.post("/lingo/data/manifests", json={"root": root})
    assert built.status_code == 200 and built.json()["version"] == "v001"
    assert client.post("/lingo/data/manifests/v001/verify", json={"root": root}).json()["usable"] is True
    planned = client.post("/lingo/data/withdraw", json={"root": root, "speaker": sample.SPEAKER}).json()
    assert planned["done"] is False and planned["manifests"] == ["v001"]


def test_http_refusals(tmp_path):
    client = _client()
    broken = str(sample.build_broken(tmp_path / "broken", "consent_scope"))
    refused = client.post(f"/lingo/data/takes/{sample.TAKE}/approve", json={"root": broken, "reviewer": "rev_01"})
    assert refused.status_code == 409
    assert "consent.scope" in {p["code"] for p in refused.json()["detail"]["problems"]}
    assert client.post("/lingo/data/takes/tk_9999/approve", json={"root": broken, "reviewer": "r"}).status_code == 404
    assert client.post(f"/lingo/data/takes/{sample.TAKE}/reject",
                       json={"root": broken, "reviewer": "r", "notes": ""}).status_code == 422
    assert client.post("/lingo/data/manifests", json={"root": broken}).status_code == 409
    assert client.post("/lingo/data/manifests/v001/verify", json={"root": broken}).status_code == 404
    assert client.post("/lingo/data/check", json={"root": "relative/path"}).status_code == 422
    assert client.post("/lingo/data/check", json={"root": str(tmp_path / "none")}).status_code == 422
    assert client.post("/lingo/data/withdraw", json={"root": broken, "speaker": "spk_999"}).status_code == 404
    assert client.post("/lingo/data/withdraw", json={"root": broken, "speaker": "../x"}).status_code == 422
