"""End-to-end extraction: complete stores for the official cases, failure isolation."""

import json
import re
from pathlib import Path

import jsonschema
import pytest

from conftest import CLAIMS_FILE, ROOT, SAMPLE_CLAIM_FILE
from vericlaim.agents import estimate_agent, policy_agent
from vericlaim.errors import ErrorState, IssueCode
from vericlaim.extraction import extract_from_file
from vericlaim.schemas import Evidence

OFFICIAL = ["CLM-SYN-001", "CLM-SYN-002", "CLM-SYN-003", "CLM-SYN-004"]


@pytest.fixture(scope="module")
def stores():
    return {cid: extract_from_file(CLAIMS_FILE, cid) for cid in OFFICIAL}


def attr(store, eid, key):
    e = store.get(eid)
    return e.attributes.get(key) if e else None


@pytest.mark.parametrize("cid", OFFICIAL)
def test_official_case_yields_a_valid_contract_conformant_store(stores, cid, official_schema):
    r = stores[cid]
    assert r.store is not None and r.issues == []
    jsonschema.Draft202012Validator(official_schema).validate(r.store.model_dump(mode="json"))
    # extraction does not assess fraud or consistency, and says so
    assert r.store.fraud.assessed is False and r.store.consistency.assessed is False
    assert r.clause_ids == {"C-01", "C-02", "C-03", "C-04", "C-05"}
    assert [t.step for t in r.trace] == ["form_agent", "attachments", "estimate_agent", "image_agent", "policy_agent", "contract_agent"]
    assert all(t.status == "ok" for t in r.trace)
    assert {f"ev-contract-c-0{i}" for i in range(1, 6)} <= r.store.ids()


@pytest.mark.parametrize("cid", OFFICIAL)
def test_every_evidence_cites_an_existing_source_file(stores, cid):
    known = {"claims.json", "policies.json", "auto-policy-synthetic.md"}
    known |= {Path(p).name for p in json.loads(CLAIMS_FILE.read_text())[OFFICIAL.index(cid)]["attachments"]}
    for e in stores[cid].store.evidences:
        assert e.source_ref, e.evidence_id
        assert e.source_ref.split("#", 1)[0] in known, (e.evidence_id, e.source_ref)


def test_syn_001_has_everything_an_automatic_decision_would_need(stores):
    s = stores["CLM-SYN-001"].store
    assert stores["CLM-SYN-001"].clean
    assert attr(s, "ev-form-incident-type", "incident_type") == "collision"
    assert attr(s, "ev-pdf-repair-estimate-amount", "amount_eur") == 1850
    assert attr(s, "ev-policy-deductible", "deductible_eur") == 300
    assert "collision_damage" in attr(s, "ev-policy-coverage", "coverage")


def test_syn_002_has_no_repair_evidence_and_does_not_invent_one(stores):
    r = stores["CLM-SYN-002"]
    assert not any(e.attributes.get("amount_role") == "estimate" for e in r.store.evidences)
    assert attr(r.store, "ev-form-attachments", "declared_kinds") == ["image"]
    assert attr(r.store, "ev-form-declared-amount", "amount_eur") == 4200      # the claimant's figure only


def test_syn_003_contradictions_are_preserved_not_reconciled(stores):
    s = stores["CLM-SYN-003"].store
    assert attr(s, "ev-form-declared-amount", "amount_eur") == 9800
    assert attr(s, "ev-pdf-repair-estimate-amount", "amount_eur") == 1850
    assert attr(s, "ev-pdf-repair-estimate-date", "document_date") < attr(s, "ev-form-incident-date", "incident_date")


def test_syn_004_records_peril_and_coverage_without_judging(stores):
    s = stores["CLM-SYN-004"].store
    assert attr(s, "ev-form-incident-type", "incident_type") == "mechanical_failure"
    assert attr(s, "ev-policy-coverage", "coverage") == ["third_party_liability"]


def test_sample_claim_reports_its_gaps(official_schema):
    r = extract_from_file(SAMPLE_CLAIM_FILE)
    assert r.store is not None
    jsonschema.Draft202012Validator(official_schema).validate(r.store.model_dump(mode="json"))
    assert {"ev-form-incident-type-missing", "ev-policy-not-found"} <= r.store.ids()
    assert ErrorState.INVALID_INPUT in r.error_states and not r.clean
    # the form's inline policy is a declaration, never turned into a policy record
    assert not any(e.evidence_id.startswith("ev-policy-coverage") for e in r.store.evidences)


# --- failure isolation: a failure can never look like a clean extraction ----------------

def test_crashing_agent_becomes_an_explicit_failure(monkeypatch):
    def boom(claim, checks):
        raise RuntimeError("parser exploded")
    monkeypatch.setattr(estimate_agent, "run", boom)
    r = extract_from_file(CLAIMS_FILE, "CLM-SYN-001")
    assert r.store is not None
    failed = r.store.get("ev-agent-estimate-agent-failed")
    assert failed.attributes["error_state"] == "extraction_failed"
    assert "parser exploded" in failed.attributes["error"]
    assert ErrorState.EXTRACTION_FAILED in r.error_states and not r.clean
    assert not any(e.attributes.get("amount_role") == "estimate" for e in r.store.evidences)
    assert [t.status for t in r.trace if t.step == "estimate_agent"] == ["failed"]


def test_agents_producing_colliding_ids_yield_no_store(monkeypatch):
    def colliding(claim, path):
        return [Evidence(evidence_id="ev-form-incident-date", source_type="contract", claim="clash", confidence=1)]
    monkeypatch.setattr(policy_agent, "run", colliding)
    r = extract_from_file(CLAIMS_FILE, "CLM-SYN-001")
    assert r.store is None
    assert [i.code for i in r.issues] == [IssueCode.DUPLICATE_EVIDENCE_ID]
    assert ErrorState.EXTRACTION_FAILED in r.error_states and not r.clean


def test_extraction_is_deterministic():
    a = extract_from_file(CLAIMS_FILE, "CLM-SYN-003").store.model_dump(mode="json")
    b = extract_from_file(CLAIMS_FILE, "CLM-SYN-003").store.model_dump(mode="json")
    assert a == b


def test_no_claim_id_is_hardcoded_in_the_package():
    pattern = re.compile(r"CLM-(SYN|DEMO|GEN)-")
    offenders = [p.name for p in (ROOT / "vericlaim").rglob("*.py") if pattern.search(p.read_text(encoding="utf-8"))]
    assert offenders == []
