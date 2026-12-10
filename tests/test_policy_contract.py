"""Policy record and contract clauses as traceable evidence."""

import json

import pytest

from conftest import CLAIMS_FILE, CONTRACT_FILE, POLICIES_FILE
from vericlaim.agents import contract_agent, policy_agent
from vericlaim.ingest import load_claim


def by_id(evidences):
    return {e.evidence_id: e for e in evidences}


# --- policy -------------------------------------------------------------------

def test_policy_record_becomes_three_evidences():
    ev = by_id(policy_agent.run(load_claim(CLAIMS_FILE, "CLM-SYN-003"), POLICIES_FILE))
    assert set(ev) == {"ev-policy-coverage", "ev-policy-period", "ev-policy-deductible"}
    assert ev["ev-policy-coverage"].attributes["coverage"] == ["collision_damage"]
    assert ev["ev-policy-period"].attributes == {"effective_from": "2026-06-01", "effective_to": "2026-12-31",
                                                 "policy_id": "POL-SYN-AUTO-003"}
    assert ev["ev-policy-deductible"].attributes["deductible_eur"] == 750
    assert ev["ev-policy-deductible"].source_ref == "policies.json#/2/deductible_eur"
    # the window is reported, not judged: no "in period" verdict at extraction time
    assert not any("in_period" in e.attributes or "active" in e.attributes for e in ev.values())


def test_policy_values_match_the_registry_pointer():
    registry = json.loads(POLICIES_FILE.read_text())
    for cid in ["CLM-SYN-001", "CLM-SYN-002", "CLM-SYN-003", "CLM-SYN-004"]:
        for e in policy_agent.run(load_claim(CLAIMS_FILE, cid), POLICIES_FILE):
            idx, field = e.source_ref.split("#/")[1].split("/")
            assert registry[int(idx)]["policy_id"] == e.attributes["policy_id"]
            if field in e.attributes:
                assert registry[int(idx)][field] == e.attributes[field]


def test_unknown_policy_is_reported_not_replaced_by_the_form():
    c = load_claim(CLAIMS_FILE, "CLM-SYN-001").model_copy(update={"policy_id": "POL-UNKNOWN-9"})
    (ev,) = policy_agent.run(c, POLICIES_FILE)
    assert ev.evidence_id == "ev-policy-not-found"
    assert ev.attributes["error_state"] == "invalid_input"


def test_missing_registry_is_extraction_failed(tmp_path):
    (ev,) = policy_agent.run(load_claim(CLAIMS_FILE, "CLM-SYN-001"), tmp_path / "policies.json")
    assert ev.attributes["policy_status"] == "registry_unavailable"
    assert ev.attributes["error_state"] == "extraction_failed"


def test_malformed_record_keeps_valid_fields_and_flags_the_rest(tmp_path):
    reg = json.loads(POLICIES_FILE.read_text())
    reg[0]["deductible_eur"] = "trois cents"
    reg[0]["effective_to"] = "2025-01-01"          # ends before it starts
    p = tmp_path / "policies.json"
    p.write_text(json.dumps(reg))
    ev = by_id(policy_agent.run(load_claim(CLAIMS_FILE, "CLM-SYN-001"), p))
    assert "ev-policy-coverage" in ev
    assert "ev-policy-deductible" not in ev and "ev-policy-period" not in ev
    assert ev["ev-policy-record-invalid"].attributes["invalid_fields"] == ["effective_period", "deductible_eur"]


def test_duplicate_policy_ids_are_not_resolved(tmp_path):
    reg = json.loads(POLICIES_FILE.read_text())
    reg.append(dict(reg[0], deductible_eur=0))
    p = tmp_path / "policies.json"
    p.write_text(json.dumps(reg))
    (ev,) = policy_agent.run(load_claim(CLAIMS_FILE, "CLM-SYN-001"), p)
    assert ev.evidence_id == "ev-policy-duplicate"


# --- contract clauses -------------------------------------------------------------

def test_each_clause_is_a_citable_evidence_with_exact_lines():
    result = contract_agent.parse(CONTRACT_FILE)
    assert result.clause_ids == {"C-01", "C-02", "C-03", "C-04", "C-05"}
    assert result.problems == []
    lines = CONTRACT_FILE.read_text(encoding="utf-8").splitlines()
    for e in result.evidences:
        first, last = e.attributes["line_start"], e.attributes["line_end"]
        assert e.source_ref.startswith("auto-policy-synthetic.md#L")
        verbatim = " ".join(" ".join(l.split()) for l in lines[first - 1:last] if l.strip())
        assert e.claim == verbatim == e.attributes["text"]
        assert lines[e.attributes["heading_line"] - 1].startswith(f"## Clause {e.attributes['clause_id']}")
    c03 = next(e for e in result.evidences if e.evidence_id == "ev-contract-c-03")
    assert "Missing evidence does not prove fraud" in c03.claim


@pytest.mark.parametrize("text, problem, valid_ids", [
    ("## Clause C-01 - A\nbody\n## Clause 7 Oops\nbody\n", "malformed clause heading", {"C-01"}),
    ("## Clause C-01 - A\nbody\n## Clause C-01 - Again\nother\n", "duplicate clause id C-01", {"C-01"}),
    ("## Clause C-01 - A\n\n## Clause C-02 - B\nbody\n", "clause C-01 (line 1) is empty", {"C-02"}),
    ("# Just a title\nno clauses here\n", "contract contains no clause", set()),
])
def test_malformed_contracts_are_reported(tmp_path, text, problem, valid_ids):
    p = tmp_path / "contract.md"
    p.write_text(text, encoding="utf-8")
    result = contract_agent.parse(p)
    assert result.clause_ids == valid_ids
    assert any(problem in pr for pr in result.problems)
    issue = next(e for e in result.evidences if e.evidence_id == "ev-contract-parse-issues")
    assert issue.attributes["error_state"] == "extraction_failed"


def test_unreadable_contract(tmp_path):
    result = contract_agent.parse(tmp_path / "missing.md")
    assert result.clause_ids == set() and result.problems
