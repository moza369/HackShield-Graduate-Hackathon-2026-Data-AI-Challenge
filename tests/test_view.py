"""Presentation adapter: every displayed value comes from the pipeline output."""

import json
import subprocess
import sys

import pytest

from conftest import CLAIMS_FILE, ROOT, official_claims, write_claims
from vericlaim import view
from vericlaim.pipeline import process

CASES = [(c["claim_id"], c["path"], c["claim_param"]) for c in view.demo_claims()]


def test_demo_claims_are_read_from_the_kit():
    ids = [c[0] for c in CASES]
    raw = [c["claim_id"] for c in json.loads(CLAIMS_FILE.read_text())]
    assert ids[:4] == raw and ids[4] == json.loads((ROOT / "data/sample-claim/claim.json").read_text())["claim_id"]


@pytest.mark.parametrize("cid, path, param", CASES)
def test_view_mirrors_the_pipeline(cid, path, param):
    v = view.run(path, param)
    d = process(path, param).decision
    json.dumps(v)                                                      # plain data only
    assert v["header"]["claim_id"] == cid
    assert (v["decision"]["decision"], v["decision"]["route"]) == (d.decision, d.route)
    assert v["decision"]["citations"] == d.citations
    assert v["decision"]["eligible_amount_eur"] == d.eligible_amount_eur
    assert (v["fraud"]["score"], v["fraud"]["risk"]) == (d.fraud_score, d.fraud_risk)
    assert v["photos"]["overall"] == d.visual_check
    assert v["review"]["reasons"] == d.review_reasons
    assert sorted(c["clause_id"] for c in v["clauses"] if c["cited"]) == sorted(c for c in d.citations if c.startswith("C-"))
    assert {e["evidence_id"] for e in v["evidences"] if e["cited"]} == {c for c in d.citations if c.startswith("ev-")}


@pytest.mark.parametrize("cid, path, param", CASES)
def test_raw_document_contents_are_not_exposed_as_attributes(cid, path, param):
    v = view.run(path, param)
    for e in v["evidences"]:
        assert not set(e["attributes"]) & view.HIDDEN_ATTRIBUTES, e["evidence_id"]


def test_signals_are_split_by_category():
    v = view.run(CLAIMS_FILE, "CLM-SYN-003")
    assert [s["name"] for s in v["indicators"]] == ["amount_mismatch", "document_predates_incident"]
    assert all(s["weight"] == 0.4 for s in v["indicators"]) and v["inconsistencies"] == []
    v4 = view.run(CLAIMS_FILE, "CLM-SYN-004")
    assert [s["name"] for s in v4["inconsistencies"]] == ["estimate_unrelated_to_declared_event"]
    assert v4["indicators"] == [] and v4["fraud"]["risk"] == "unknown"
    assert "never proof" in v4["fraud"]["limitations"]


def test_photos_are_never_shown_as_damage_confirmation():
    v = view.run(CLAIMS_FILE, "CLM-SYN-001")
    (photo,) = v["photos"]["items"]
    assert photo["visual_status"] == "not_analysed" and photo["damage_assessment"] == "not_performed"
    assert "damage_present" not in json.dumps(v)
    assert view.run(CLAIMS_FILE, "CLM-SYN-004")["photos"] == {
        "overall": "no_images", "overall_label": "No photo attached", "items": []}


def test_unreadable_photo_is_shown_as_unusable(kit):
    claims = official_claims()
    (kit / "sample-claim" / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n broken")
    claims[0]["attachments"][0] = "../sample-claim/photo.png"
    v = view.run(write_claims(kit, claims), "CLM-SYN-001")
    assert v["photos"]["overall"] == "unusable"
    assert v["photos"]["items"][0]["quality"] == "unreadable"
    assert v["review"]["problems"] and v["decision"]["route"] == "human_review"


def test_missing_file_is_a_view_not_a_crash(tmp_path):
    v = view.run(tmp_path / "nope.json")
    assert v["error"] is None and v["header"]["fatal_error"]
    assert v["decision"]["error_state"] == "invalid_input" and v["decision"]["citation_status"] == "not_applicable"
    assert v["evidences"] == [] and v["clauses"] == []


def test_unexpected_crash_becomes_an_error_message(monkeypatch):
    monkeypatch.setattr(view, "process", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    assert view.run(CLAIMS_FILE, "CLM-SYN-001") == {"error": "Processing failed (RuntimeError): boom"}


def test_core_package_does_not_import_streamlit():
    code = "import sys, vericlaim.view, vericlaim.cli, vericlaim.pipeline; assert 'streamlit' not in sys.modules"
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode == 0


# --- workflow stages: read from real pipeline output, never assumed -------------------------

STAGES = ["received", "extraction", "validation", "policy", "fraud", "decision"]


def stage_map(v):
    assert [s["key"] for s in v["workflow"]] == STAGES
    return {s["key"]: s["status"] for s in v["workflow"]}


@pytest.mark.parametrize("cid", ["CLM-SYN-001", "CLM-SYN-002", "CLM-SYN-003", "CLM-SYN-004"])
def test_official_cases_complete_every_stage(cid):
    assert set(stage_map(view.run(CLAIMS_FILE, cid)).values()) == {"completed"}


def test_demo_claim_shows_issues_and_a_skipped_policy_stage():
    sample = next(c for c in view.demo_claims() if c["claim_param"] is None)
    s = stage_map(view.run(sample["path"]))
    assert s["extraction"] == "issues" and s["policy"] == "skipped" and s["decision"] == "completed"


def test_missing_file_fails_intake_and_skips_the_rest(tmp_path):
    s = stage_map(view.run(tmp_path / "nope.json"))
    assert s["received"] == "failed" and set(list(s.values())[1:]) == {"skipped"}


def test_crashed_arbiter_is_shown_as_failed_stages(monkeypatch):
    from vericlaim import arbiter
    monkeypatch.setattr(arbiter, "decide", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    s = stage_map(view.run(CLAIMS_FILE, "CLM-SYN-001"))
    assert s["policy"] == "failed" and s["decision"] == "failed"


def test_rejected_decision_is_a_failed_final_stage(monkeypatch):
    from vericlaim import arbiter
    real = arbiter._decide
    monkeypatch.setattr(arbiter, "_decide", lambda st, c: real(st, c).model_copy(
        update={"citations": real(st, c).citations + ["ev-invented"]}))
    v = view.run(CLAIMS_FILE, "CLM-SYN-001")
    assert stage_map(v)["decision"] == "failed" and v["status"] == "rejected"


def test_no_stage_claims_photo_analysis():
    v = view.run(CLAIMS_FILE, "CLM-SYN-001")
    text = json.dumps(v["workflow"]).lower()
    assert "photo content not analysed" in text
    assert "photo analysis" not in text and "damage detected" not in text


# --- readable labels keep the codes ---------------------------------------------------------

def test_every_reason_code_from_the_perturbations_has_a_label(tmp_path):
    import shutil
    from vericlaim import evaluate
    codes = set()
    for i, p in enumerate(evaluate.PERTURBATIONS):
        kit = tmp_path / f"k{i}" / "data"
        shutil.copytree(ROOT / "data" / "synthetic-dataset", kit / "synthetic-dataset")
        shutil.copytree(ROOT / "data" / "sample-claim", kit / "sample-claim")
        codes |= set(view.run(p["apply"](kit), evaluate.base_claim_id())["review"]["reasons"])
    sample = next(c for c in view.demo_claims() if c["claim_param"] is None)
    codes |= set(view.run(sample["path"])["review"]["reasons"])
    for code in codes:
        assert view.reason_label(code) != view.humanize(code), code


@pytest.mark.parametrize("code, label", [
    ("form_missing:incident.type", "Claim form: incident type missing"),
    ("form_invalid:incident.date", "Claim form: incident date invalid"),
    ("image_too_dark", "Photo too dark"),
    ("low_confidence:ev-policy-deductible", "Low-confidence evidence (ev-policy-deductible)"),
    ("something_new", "Something new"),
])
def test_reason_labels(code, label):
    assert view.reason_label(code) == label


def test_review_reasons_carry_label_and_code():
    v = view.run(CLAIMS_FILE, "CLM-SYN-003")
    assert v["review"]["reason_labels"] == [
        {"code": "amount_mismatch", "label": "Declared amount exceeds the estimate"},
        {"code": "document_predates_incident", "label": "Estimate dated before the incident"}]


def test_status_and_summary_rows_follow_the_decision():
    expected = {"CLM-SYN-001": "covered", "CLM-SYN-002": "human_review",
                "CLM-SYN-003": "fraud_review", "CLM-SYN-004": "not_covered"}
    for cid in expected:
        v = view.run(CLAIMS_FILE, cid)
        d = v["decision"]
        derived = ("fraud_review" if d["route"] == "fraud_review" else "human_review" if d["route"] == "human_review"
                   else d["decision"])
        assert v["status"] == view.status_of(v) == derived
        row = view.summary_row(v)
        assert (row["claim_id"], row["status"], row["decision"]) == (cid, derived, d["decision_label"])
    assert view.summary_row({"error": "x"}, "f.json")["status"] == "error"


# --- uploads ----------------------------------------------------------------------------------

def test_uploads_are_flattened_and_the_claim_file_found(tmp_path):
    claim = view.save_uploads([("../../evil/claims.json", b"[]"), ("devis.txt", b"x"), ("policies.json", b"[]")], tmp_path)
    assert claim == tmp_path / "claims.json"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["claims.json", "devis.txt", "policies.json"]
    assert not (tmp_path.parent / "evil").exists()


@pytest.mark.parametrize("files, message", [
    ([("run.sh", b"x")], "unsupported file type"),
    ([(".hidden.json", b"x")], "invalid file name"),
    ([("devis.txt", b"x")], "upload one claim JSON"),
    ([("a.json", b"[]"), ("b.json", b"[]")], "several JSON files"),
])
def test_bad_uploads_are_rejected(tmp_path, files, message):
    with pytest.raises(ValueError, match=message):
        view.save_uploads(files, tmp_path)


def test_oversized_upload_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(view, "MAX_UPLOAD_BYTES", 10)
    with pytest.raises(ValueError, match="too large"):
        view.save_uploads([("claim.json", b"x" * 11)], tmp_path)


def test_claim_ids_in_a_file(tmp_path):
    assert view.claim_ids_in(CLAIMS_FILE) == ["CLM-SYN-001", "CLM-SYN-002", "CLM-SYN-003", "CLM-SYN-004"]
    bad = tmp_path / "x.json"
    bad.write_text("{ nope")
    assert view.claim_ids_in(bad) == []
