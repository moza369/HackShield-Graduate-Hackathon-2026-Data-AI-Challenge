"""CLI: exit codes, structured output, no raw document contents."""

import json
import subprocess
import sys

import pytest

from conftest import ROOT, official_claims, write_claims
from vericlaim import arbiter, cli


def run_cli(*args, cwd=ROOT):
    return subprocess.run([sys.executable, "-m", "vericlaim", *args], cwd=cwd, capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize("claim_id, code", [
    ("CLM-SYN-001", 0),       # covered, automatic
    ("CLM-SYN-002", 10),      # human review (no estimate)
    ("CLM-SYN-003", 10),      # fraud review
    ("CLM-SYN-004", 0),       # not covered, automatic
])
def test_exit_codes_for_official_cases(claim_id, code):
    r = run_cli("process", "data/synthetic-dataset", "--claim-id", claim_id)
    assert r.returncode == code, r.stderr
    assert f"Claim            : {claim_id}" in r.stdout


def test_sample_kit_directory_is_invalid_input():
    r = run_cli("process", "data/sample-claim")
    assert r.returncode == 20
    assert "form_missing:incident.type" in r.stdout and "policy_not_found" in r.stdout


def test_claim_file_path_works_like_a_directory():
    r = run_cli("process", "data/synthetic-dataset/claims.json", "--claim-id", "CLM-SYN-001")
    assert r.returncode == 0 and "1550 EUR" in r.stdout


def test_summary_shows_the_required_fields():
    out = run_cli("process", "data/synthetic-dataset", "--claim-id", "CLM-SYN-003").stdout
    for label in ["Claim", "Extraction", "Coverage", "Route", "Fraud risk", "Reasons",
                  "Evidence cited", "Clauses cited", "Citation check"]:
        assert label in out
    assert "C-04" in out and "ev-pdf-repair-estimate-date" in out


def test_normal_output_does_not_print_document_contents():
    for cid, secrets in [("CLM-SYN-001", ["Lateral impact while parking", "Montant total TTC", "DEV-001"]),
                         ("CLM-SYN-003", ["alleged overnight incident", "Date du devis"])]:
        out = run_cli("process", "data/synthetic-dataset", "--claim-id", cid).stdout
        for s in secrets:
            assert s not in out, (cid, s)


def test_explain_flag_adds_the_explanation():
    out = run_cli("process", "data/synthetic-dataset", "--claim-id", "CLM-SYN-001", "--explain").stdout
    assert "franchise de 300 EUR" in out


def test_json_output_is_machine_readable():
    r = run_cli("process", "data/synthetic-dataset", "--claim-id", "CLM-SYN-002", "--json")
    row = json.loads(r.stdout)
    assert row["route"] == "human_review" and row["clauses_cited"] == ["C-03"]
    assert row["fraud_risk"] == "unknown" and row["citations_valid"] is True


def test_out_writes_case_files(tmp_path):
    r = run_cli("process", "data/synthetic-dataset", "--claim-id", "CLM-SYN-001", "--out", str(tmp_path))
    assert r.returncode == 0
    assert {p.name for p in (tmp_path / "CLM-SYN-001").iterdir()} == {"decision.json", "evidence-store.json", "stages.json"}


def test_missing_path_and_empty_directory_are_invalid_input(tmp_path):
    assert run_cli("process", "data/does-not-exist").returncode == 20
    r = run_cli("process", str(tmp_path))
    assert r.returncode == 20 and "neither claim.json nor claims.json" in r.stderr


def test_malformed_claim_file_is_invalid_input(kit):
    (kit / "synthetic-dataset" / "claims.json").write_text("{ broken", encoding="utf-8")
    r = run_cli("process", str(kit / "synthetic-dataset"), "--claim-id", "CLM-SYN-001")
    assert r.returncode == 20 and "not applicable" in r.stdout


def test_unreadable_photo_is_review_and_ambiguous_estimate_is_failure(kit):
    claims = official_claims()
    (kit / "sample-claim" / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n broken")
    claims[0]["attachments"][0] = "../sample-claim/photo.png"
    write_claims(kit, claims)
    assert run_cli("process", str(kit / "synthetic-dataset"), "--claim-id", "CLM-SYN-001").returncode == 10
    claims[0]["attachments"][0] = "../sample-claim/damage-left-side.svg"
    (kit / "sample-claim" / "devis.txt").write_text("Total TTC : 100 EUR\nTotal TTC : 900 EUR\n", encoding="utf-8")
    claims[0]["attachments"][1] = "../sample-claim/devis.txt"
    write_claims(kit, claims)
    assert run_cli("process", str(kit / "synthetic-dataset"), "--claim-id", "CLM-SYN-001").returncode == 30


def test_kit_directory_uses_its_own_policies_and_contract(kit):
    reg = json.loads((kit / "synthetic-dataset" / "policies.json").read_text())
    reg[0]["deductible_eur"] = 100
    (kit / "synthetic-dataset" / "policies.json").write_text(json.dumps(reg))
    r = run_cli("process", str(kit / "synthetic-dataset"), "--claim-id", "CLM-SYN-001")
    assert r.returncode == 0 and "1750 EUR" in r.stdout


def test_usage_error_exit_code():
    assert run_cli().returncode == 2


# --- in-process: failure paths that need monkeypatching ------------------------------------

def test_crash_is_a_processing_failure(monkeypatch, capsys):
    from vericlaim import pipeline
    monkeypatch.setattr(pipeline, "process", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("disk on fire")))
    assert cli.main(["process", str(ROOT / "data" / "synthetic-dataset"), "--claim-id", "CLM-SYN-001"]) == 30
    assert "disk on fire" in capsys.readouterr().err


def test_rejected_decision_is_a_processing_failure(monkeypatch, capsys):
    real = arbiter._decide
    monkeypatch.setattr(arbiter, "_decide", lambda s, c: real(s, c).model_copy(
        update={"citations": real(s, c).citations + ["ev-invented"]}))
    code = cli.main(["process", str(ROOT / "data" / "synthetic-dataset"), "--claim-id", "CLM-SYN-001"])
    out = capsys.readouterr().out
    assert code == 30
    assert "FAILED - decision rejected" in out and "human_review" in out
