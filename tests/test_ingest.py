"""Claim ingestion: both official formats, fatal errors, and field problems kept raw."""

import json

import pytest

from conftest import CLAIMS_FILE, SAMPLE_CLAIM_FILE, official_claims, write_claims
from vericlaim.agents import form_agent
from vericlaim.errors import ErrorState
from vericlaim.extraction import extract_from_file
from vericlaim.ingest import IngestError, load_claim, load_claims


def ids(evidences):
    return {e.evidence_id: e for e in evidences}


# --- the two official formats -----------------------------------------------------

def test_synthetic_format_loads_all_cases():
    claims = load_claims(CLAIMS_FILE)
    assert [c.claim_id for c in claims] == ["CLM-SYN-001", "CLM-SYN-002", "CLM-SYN-003", "CLM-SYN-004"]
    third = claims[2]
    assert third.source_format == "synthetic"
    assert third.declared_amount_eur == 9800
    assert third.pointers["declared_amount"] == "/2/estimated_amount_eur"
    assert third.ref("incident.date") == "claims.json#/2/incident/date"
    assert [a.kind for a in third.attachments] == ["image", "document"]
    assert third.issues == []


def test_sample_format_loads_with_inline_policy_and_nested_amount():
    c = load_claim(SAMPLE_CLAIM_FILE)
    assert c.source_format == "sample"
    assert c.declared_amount_eur == 1850
    assert c.pointers["declared_amount"] == "/incident/estimated_amount_eur"
    assert c.policy_id == "POL-SYN-001" and c.declared_deductible_eur == 300
    assert c.declared_at.date().isoformat() == "2026-11-18"
    assert len(c.attachments) == 4
    # the sample format has no incident type: reported, not invented
    assert c.incident_type is None
    assert [(i.field, i.problem) for i in c.issues] == [("incident.type", "missing")]


def test_attachment_paths_resolve_relative_to_the_claim_file():
    c = load_claim(CLAIMS_FILE, "CLM-SYN-001")
    assert all(a.path.is_file() for a in c.attachments)
    assert c.attachments[0].pointer == "/0/attachments/0"


# --- fatal errors -> invalid_input, returned not raised ------------------------------

def test_malformed_json_is_invalid_input(tmp_path):
    bad = tmp_path / "claims.json"
    bad.write_text('[{"claim_id": "X-1", ', encoding="utf-8")
    with pytest.raises(IngestError) as exc:
        load_claims(bad)
    assert exc.value.error_state is ErrorState.INVALID_INPUT
    r = extract_from_file(bad, "X-1")
    assert r.store is None and r.fatal_state is ErrorState.INVALID_INPUT and not r.clean


def test_missing_claim_file_is_invalid_input(tmp_path):
    r = extract_from_file(tmp_path / "nope.json")
    assert r.fatal_state is ErrorState.INVALID_INPUT and "not found" in r.fatal_error


@pytest.mark.parametrize("payload", [[{"policy_id": "P"}], [{"claim_id": "   "}], ["just a string"], 42])
def test_claims_without_identity_are_rejected(tmp_path, payload):
    p = tmp_path / "claims.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(IngestError):
        load_claims(p)


def test_duplicate_claim_ids_rejected(kit):
    claims = official_claims()
    claims[1]["claim_id"] = claims[0]["claim_id"]
    with pytest.raises(IngestError, match="duplicate"):
        load_claims(write_claims(kit, claims))


def test_unknown_claim_id_rejected():
    with pytest.raises(IngestError, match="not found"):
        load_claim(CLAIMS_FILE, "CLM-NOPE-999")


# --- field problems: kept raw, never repaired, become evidence -------------------------

def test_invalid_incident_date_is_kept_raw_and_reported(kit):
    claims = official_claims()
    claims[0]["incident"]["date"] = "2026-13-45"
    c = load_claim(write_claims(kit, claims), "CLM-SYN-001")
    assert c.incident_date is None
    ev = ids(form_agent.run(c))
    assert "ev-form-incident-date" not in ev
    bad = ev["ev-form-incident-date-invalid"]
    assert bad.attributes["raw_value"] == "2026-13-45"
    assert bad.attributes["error_state"] == "invalid_input"
    assert bad.source_ref == "claims.json#/0/incident/date"


@pytest.mark.parametrize("amount", [-100, "1850", True, None])
def test_invalid_or_missing_declared_amount_reported(kit, amount):
    claims = official_claims()
    claims[0]["estimated_amount_eur"] = amount
    c = load_claim(write_claims(kit, claims), "CLM-SYN-001")
    assert c.declared_amount_eur is None
    ev = ids(form_agent.run(c))
    assert "ev-form-declared-amount" not in ev
    status = "missing" if amount is None else "invalid"
    assert ev[f"ev-form-declared-amount-{status}"].attributes["form_status"] == status


def test_missing_description_reported(kit):
    claims = official_claims()
    del claims[0]["incident"]["description"]
    c = load_claim(write_claims(kit, claims), "CLM-SYN-001")
    ev = ids(form_agent.run(c))
    assert "ev-form-incident-description-missing" in ev
    assert "ev-form-incident-description" not in ev


def test_form_evidence_values_match_their_json_pointer():
    """Every form value can be found again at the pointer it cites."""
    raw = official_claims()
    for claim in load_claims(CLAIMS_FILE):
        for e in form_agent.run(claim):
            pointer = e.source_ref.split("#", 1)[1]
            node = raw
            for part in pointer.strip("/").split("/"):
                node = node[int(part)] if isinstance(node, list) else node[part]
            value = next((v for k, v in e.attributes.items()
                          if k in ("incident_date", "incident_type", "description", "amount_eur", "policy_id", "reported_by")), None)
            if value is not None:
                assert node == value, (claim.claim_id, e.evidence_id)
