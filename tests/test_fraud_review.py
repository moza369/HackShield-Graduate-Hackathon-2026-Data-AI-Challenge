"""Regression tests for the fraud-scoring review.

Three levels are kept apart: document inconsistency (reported, never weighted),
suspicious indicator (weighted), supported suspicion (>= 2 corroborating strong
indicators, the only way to reach "high").
"""

import json

import pytest

from conftest import CLAIMS_FILE, ROOT, official_claims, write_claims
from vericlaim import fraud
from vericlaim.fraud import HIGH_THRESHOLD, MEDIUM_THRESHOLD, risk_level
from vericlaim.pipeline import process

EXPECTED = {e["claim_id"]: e for e in json.loads((ROOT / "data/synthetic-dataset/expected-results.json").read_text())}

# claim -> (indicators, inconsistencies, score, band, decision, route, clauses that must be cited)
OFFICIAL = {
    "CLM-SYN-001": ([], [], 0.0, "low", "covered", "automatic", ["C-01", "C-05"]),
    "CLM-SYN-002": ([], [], 0.0, "unknown", "undetermined", "human_review", ["C-03"]),
    "CLM-SYN-003": (["amount_mismatch", "document_predates_incident"], [], 0.8, "high",
                    "undetermined", "fraud_review", ["C-01", "C-04"]),
    "CLM-SYN-004": ([], ["estimate_unrelated_to_declared_event"], 0.0, "unknown",
                    "not_covered", "automatic", ["C-02"]),
}


@pytest.fixture(scope="module")
def official():
    return {cid: process(CLAIMS_FILE, cid) for cid in OFFICIAL}


@pytest.mark.parametrize("cid", sorted(OFFICIAL))
def test_official_fraud_assessment(official, cid):
    indicators, inconsistencies, score, band, decision, route, clauses = OFFICIAL[cid]
    r = official[cid]
    details = r.store.consistency.details
    assert [s.name for s in details if s.category == "suspicious_indicator"] == indicators
    assert [s.name for s in details if s.category == "inconsistency"] == inconsistencies
    assert [s.name for s in r.store.fraud.details] == indicators            # only indicators are weighted
    assert r.decision.fraud_score == pytest.approx(score)
    assert r.decision.fraud_risk == band == risk_level(r.store.fraud)
    # the decision itself is unchanged by the fraud review
    assert (r.decision.decision, r.decision.route) == (decision, route)
    assert (decision, route) == (EXPECTED[cid]["coverage_decision"], EXPECTED[cid]["route"])
    assert set(clauses) <= set(r.decision.citations) and r.decision.validation.valid


def test_every_signal_has_a_category_and_cites_two_evidences(official):
    for r in official.values():
        for s in r.store.consistency.details:
            assert s.category in ("inconsistency", "suspicious_indicator")
            assert len(s.evidence_ids) == 2 and all(i in r.store.ids() for i in s.evidence_ids)


def test_only_corroborated_suspicion_is_high():
    assert (fraud.STRONG_WEIGHT * 2 >= HIGH_THRESHOLD > fraud.STRONG_WEIGHT >= MEDIUM_THRESHOLD)
    assert fraud.WEAK_WEIGHT * 3 < MEDIUM_THRESHOLD           # weak indicators alone never reach medium


def test_low_always_means_every_check_ran(official):
    for r in official.values():
        if r.decision.fraud_risk == "low":
            assert r.store.fraud.checks_skipped == []


def _run(kit, mutate):
    claims = official_claims()
    mutate(claims[0], kit)
    return process(write_claims(kit, claims), claims[0]["claim_id"])


def test_single_indicator_is_medium_and_still_reviewed(kit):
    r = _run(kit, lambda c, k: c.update(estimated_amount_eur=5200))
    assert r.decision.fraud_risk == "medium" and r.decision.route == "fraud_review"
    assert "not corroborated" in r.decision.fraud_risk_basis


def test_two_independent_indicators_are_high(kit):
    r = _run(kit, lambda c, k: (c.update(estimated_amount_eur=5200), c["incident"].update(date="2026-11-20")))
    assert r.decision.fraud_risk == "high" and r.decision.route == "fraud_review"
    assert set(r.decision.review_reasons) == {"amount_mismatch", "document_predates_incident"}


def test_unrelated_estimate_on_a_payable_claim_goes_to_human_not_fraud_review(kit):
    def mutate(c, k):
        (k / "sample-claim" / "devis-moteur.txt").write_text("Zone : moteur - embrayage\nTotal TTC : 5200 EUR\nDate : 01/11/2026\n")
        c["attachments"][1] = "../sample-claim/devis-moteur.txt"
    r = _run(kit, mutate)
    # the engine quote is dated before the incident and its total differs, but it is about another
    # repair: neither fact is counted, and the claim lacks evidence of the declared damage (C-03 spirit)
    assert r.store.fraud.details == [] and r.decision.fraud_risk == "unknown"
    assert r.decision.route == "human_review" and r.decision.review_reasons == ["repair_evidence_unrelated"]


def test_related_backdated_estimate_is_an_indicator(kit):
    r = _run(kit, lambda c, k: c["incident"].update(date="2026-11-20"))   # left-door quote dated 11-18
    sig = {s.name: s for s in r.store.consistency.details}
    assert sig["document_predates_incident"].category == "suspicious_indicator"
    assert r.decision.fraud_risk == "medium"


def test_document_inconsistencies_never_raise_the_score(kit):
    def mutate(c, k):
        (k / "sample-claim" / "devis-2.txt").write_text("Zone : portiere avant gauche\nTotal TTC : 1 300,00 €\nDate : 19/11/2026\n")
        c["attachments"].append("../sample-claim/devis-2.txt")
        c["estimated_amount_eur"] = 1000
    r = _run(kit, mutate)
    assert {s.category for s in r.store.consistency.details} == {"inconsistency"}
    assert r.store.fraud.score == 0
