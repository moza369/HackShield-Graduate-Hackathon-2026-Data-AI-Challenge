"""Citation existence and support validation."""

import pytest

from vericlaim.citations import (
    Conclusion,
    check_citations,
    check_support,
    validate_decision_citations,
)
from vericlaim.errors import ErrorState, IssueCode
from vericlaim.schemas import parse_store_or_raise

DEDUCTIBLE_EVIDENCE = {
    "evidence_id": "ev-policy-deductible",
    "source_type": "contract",
    "source_ref": "policies.json#POL-SYN-001/deductible_eur",
    "claim": "La franchise de la police est de 300 EUR.",
    "confidence": 1,
    "attributes": {"deductible_eur": 300},
}
SECOND_AMOUNT_EVIDENCE = {
    "evidence_id": "ev-form-declared-amount",
    "source_type": "form",
    "source_ref": "claim.json#/incident/estimated_amount_eur",
    "claim": "Le montant declare est de 9800 EUR.",
    "confidence": 1,
    "attributes": {"amount_eur": 9800},
}


def codes(issues):
    return [i.code for i in issues]


@pytest.fixture
def store(sample_store_data):
    sample_store_data["evidences"] += [DEDUCTIBLE_EVIDENCE, SECOND_AMOUNT_EVIDENCE]
    return parse_store_or_raise(sample_store_data)


# --- existence ------------------------------------------------------------------

def test_valid_citations_from_results_expectations_example(store, clause_ids):
    cited = ["ev-form-incident-date", "ev-pdf-estimate-amount", "C-01", "C-05"]
    assert check_citations(cited, store, clause_ids) == []


def test_contract_clauses_parsed_from_kit(clause_ids):
    assert clause_ids == {"C-01", "C-02", "C-03", "C-04", "C-05"}


def test_missing_citations_rejected(store, clause_ids):
    assert codes(check_citations([], store, clause_ids)) == [IssueCode.EMPTY_CITATIONS]


def test_fabricated_evidence_id_rejected(store, clause_ids):
    issues = check_citations(["ev-form-incident-date", "ev-pdf-invented-total", "C-01"], store, clause_ids)
    assert codes(issues) == [IssueCode.UNKNOWN_EVIDENCE]
    assert issues[0].evidence_id == "ev-pdf-invented-total"


def test_unknown_clause_rejected(store, clause_ids):
    issues = check_citations(["ev-form-incident-date", "C-09"], store, clause_ids)
    assert codes(issues) == [IssueCode.UNKNOWN_CLAUSE]


def test_clause_check_cannot_be_skipped(store):
    # an empty contract means no clause is valid; there is no "skip" mode
    assert codes(check_citations(["ev-form-incident-date", "C-01"], store, set())) == [IssueCode.UNKNOWN_CLAUSE]


@pytest.mark.parametrize("bad", ["evidence-1", "c-01", "C01", "EV-FORM", "ev_form"])
def test_malformed_citation_rejected(store, clause_ids, bad):
    issues = check_citations(["ev-form-incident-date", bad], store, clause_ids)
    assert codes(issues) == [IssueCode.MALFORMED_CITATION]


def test_clause_only_decision_rejected(store, clause_ids):
    assert codes(check_citations(["C-02"], store, clause_ids)) == [IssueCode.NO_EVIDENCE_CITATION]


def test_duplicate_citation_flagged(store, clause_ids):
    issues = check_citations(["ev-form-incident-date", "ev-form-incident-date", "C-01"], store, clause_ids)
    assert codes(issues) == [IssueCode.DUPLICATE_CITATION]


# --- support ----------------------------------------------------------------------

def test_eligible_amount_supported(store):
    c = Conclusion(kind="eligible_amount",
                   citations=["ev-pdf-estimate-amount", "ev-policy-deductible", "C-05"],
                   expected={"amount_eur": 1850, "deductible_eur": 300})
    assert check_support(c, store) == []


def test_eligible_amount_without_deductible_evidence_is_unsupported(store):
    c = Conclusion(kind="eligible_amount", citations=["ev-pdf-estimate-amount", "C-05"])
    issues = check_support(c, store)
    assert codes(issues) == [IssueCode.MISSING_SUPPORT]
    assert issues[0].field == "deductible_eur"


def test_stated_value_must_appear_in_cited_evidence(store):
    c = Conclusion(kind="eligible_amount",
                   citations=["ev-pdf-estimate-amount", "ev-policy-deductible", "C-05"],
                   expected={"amount_eur": 1900, "deductible_eur": 300})
    issues = check_support(c, store)
    assert codes(issues) == [IssueCode.VALUE_MISMATCH]
    assert issues[0].field == "amount_eur"


def test_value_present_only_in_uncited_evidence_does_not_count(store):
    # 9800 exists in the store, but the conclusion did not cite that evidence
    c = Conclusion(kind="eligible_amount",
                   citations=["ev-pdf-estimate-amount", "ev-policy-deductible", "C-05"],
                   expected={"amount_eur": 9800})
    assert codes(check_support(c, store)) == [IssueCode.VALUE_MISMATCH]


def test_coverage_conclusion_requires_a_clause(store):
    c = Conclusion(kind="eligible_amount", citations=["ev-pdf-estimate-amount", "ev-policy-deductible"])
    assert codes(check_support(c, store)) == [IssueCode.MISSING_CLAUSE_SUPPORT]


def test_existing_but_irrelevant_evidence_does_not_support_a_contradiction(store):
    # the "cite the first N evidences" pattern: ids exist, none carries an amount pair
    c = Conclusion(kind="amount_contradiction",
                   citations=["ev-form-incident-date", "ev-policy-collision-coverage", "ev-pdf-estimate-amount"])
    issues = check_support(c, store)
    assert codes(issues) == [IssueCode.MISSING_SUPPORT]
    assert "got 1" in issues[0].message


def test_amount_contradiction_supported_by_both_sides(store):
    c = Conclusion(kind="amount_contradiction",
                   citations=["ev-pdf-estimate-amount", "ev-form-declared-amount"])
    assert check_support(c, store) == []


def test_string_values_compare_case_insensitively(store):
    c = Conclusion(kind="peril_covered",
                   citations=["ev-policy-collision-coverage", "ev-form-incident-date", "C-01"],
                   expected={"coverage": "Dommages Collision"})
    # peril_covered also needs incident_type, which no cited evidence carries
    assert codes(check_support(c, store)) == [IssueCode.MISSING_SUPPORT]


def test_low_confidence_support_flagged_when_threshold_given(store):
    c = Conclusion(kind="image_damage", citations=["ev-image-left-side-damage"])
    assert check_support(c, store) == []
    issues = check_support(c, store, min_confidence=0.95)
    assert codes(issues) == [IssueCode.LOW_CONFIDENCE_SUPPORT]
    assert issues[0].evidence_id == "ev-image-left-side-damage"


def test_unknown_conclusion_kind_rejected(store):
    c = Conclusion(kind="vibes", citations=["ev-form-incident-date"])
    assert codes(check_support(c, store)) == [IssueCode.UNKNOWN_CONCLUSION_KIND]


def test_unknown_ids_are_ignored_by_support_and_left_to_existence(store):
    c = Conclusion(kind="image_damage", citations=["ev-image-invented"])
    assert codes(check_support(c, store)) == [IssueCode.MISSING_SUPPORT]


# --- decision gate ---------------------------------------------------------------------

def test_decision_gate_accepts_a_fully_supported_decision(store, clause_ids):
    report = validate_decision_citations(
        ["ev-form-incident-date", "ev-pdf-estimate-amount", "ev-policy-deductible", "C-01", "C-05"],
        store, clause_ids,
        conclusions=[Conclusion(kind="eligible_amount",
                                citations=["ev-pdf-estimate-amount", "ev-policy-deductible", "C-05"],
                                expected={"amount_eur": 1850, "deductible_eur": 300})],
    )
    assert report.valid and report.issues == [] and report.error_state is None


def test_decision_gate_rejects_fabricated_id_with_citation_invalid(store, clause_ids):
    report = validate_decision_citations(["ev-form-incident-date", "ev-made-up", "C-01"], store, clause_ids)
    assert not report.valid
    assert report.error_state is ErrorState.CITATION_INVALID
    assert codes(report.issues) == [IssueCode.UNKNOWN_EVIDENCE]


def test_decision_gate_requires_conclusion_citations_to_be_published(store, clause_ids):
    report = validate_decision_citations(
        ["ev-pdf-estimate-amount", "C-05"], store, clause_ids,
        conclusions=[Conclusion(kind="eligible_amount",
                                citations=["ev-pdf-estimate-amount", "ev-policy-deductible", "C-05"])],
    )
    assert report.error_state is ErrorState.CITATION_INVALID
    assert codes(report.issues) == [IssueCode.CITATION_NOT_PUBLISHED]


def test_decision_gate_rejects_unsupported_conclusion(store, clause_ids):
    report = validate_decision_citations(
        ["ev-form-incident-date", "ev-policy-collision-coverage", "C-04"], store, clause_ids,
        conclusions=[Conclusion(kind="amount_contradiction",
                                citations=["ev-form-incident-date", "ev-policy-collision-coverage"])],
    )
    assert report.error_state is ErrorState.CITATION_INVALID
    assert codes(report.issues) == [IssueCode.MISSING_SUPPORT]
