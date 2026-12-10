"""Consistency auditor and fraud aggregator."""

import json

import pytest

from conftest import CLAIMS_FILE, SAMPLE_CLAIM_FILE, official_claims, write_claims
from vericlaim import consistency, fraud
from vericlaim.extraction import extract_from_file
from vericlaim.fraud import StageOrderError, risk_level
from vericlaim.pipeline import assess
from vericlaim.schemas import Evidence, parse_store_or_raise


def assessed(path, cid=None):
    r = extract_from_file(path, cid)
    assert r.store is not None
    return assess(r.store)


def signals(store):
    return {s.name: s for s in store.consistency.details}


def test_clean_case_is_consistent_and_low_risk():
    s = assessed(CLAIMS_FILE, "CLM-SYN-001")
    assert s.consistency.status.value == "consistent" and s.consistency.details == []
    assert s.fraud.score == 0 and s.fraud.checks_skipped == []
    assert s.fraud.checks_run == ["declared_vs_estimate_amount", "document_date_vs_incident"]
    assert risk_level(s.fraud) == "low"


def test_contradictions_cite_both_sides():
    s = assessed(CLAIMS_FILE, "CLM-SYN-003")
    sig = signals(s)
    assert s.consistency.status.value == "inconsistent"
    assert sig["amount_mismatch"].evidence_ids == ["ev-form-declared-amount", "ev-pdf-repair-estimate-amount"]
    assert sig["amount_mismatch"].strength == "strong"
    assert sig["document_predates_incident"].evidence_ids == ["ev-form-incident-date", "ev-pdf-repair-estimate-date"]
    assert {sig["amount_mismatch"].category, sig["document_predates_incident"].category} == {"suspicious_indicator"}
    assert s.fraud.score == pytest.approx(0.8)
    assert risk_level(s.fraud) == "high"
    # wording: a signal, never an accusation
    assert all("n'est pas une preuve de fraude" in t for t in s.fraud.signals)


def test_missing_estimate_skips_checks_and_never_reports_low_risk():
    s = assessed(CLAIMS_FILE, "CLM-SYN-002")
    assert s.fraud.score == 0
    assert [c.split(":")[0] for c in s.fraud.checks_skipped] == ["declared_vs_estimate_amount", "document_date_vs_incident"]
    assert risk_level(s.fraud) == "unknown"


def test_missing_piece_is_not_a_fraud_signal(kit):
    (kit / "sample-claim" / "repair-estimate.txt").unlink()
    s = assessed(kit / "synthetic-dataset" / "claims.json", "CLM-SYN-001")
    assert s.fraud.details == [] and risk_level(s.fraud) == "unknown"


def _with(kit, cid, mutate):
    claims = official_claims()
    c = next(x for x in claims if x["claim_id"] == cid)
    mutate(c, kit)
    return assessed(write_claims(kit, claims), cid)


def test_small_amount_gap_is_not_a_signal(kit):
    s = _with(kit, "CLM-SYN-001", lambda c, k: c.update(estimated_amount_eur=2000))   # +8 %
    assert s.consistency.details == []


def test_declared_amount_below_estimate_is_weak_and_not_weighted(kit):
    s = _with(kit, "CLM-SYN-001", lambda c, k: c.update(estimated_amount_eur=1200))   # -35 %
    assert signals(s)["amount_below_estimate"].strength == "weak"
    assert s.consistency.status.value == "ambiguous"
    assert s.fraud.score == 0


def test_conflicting_estimates_are_weak(kit):
    def mutate(c, k):
        (k / "sample-claim" / "devis-2.txt").write_text("Total TTC : 4 200,00 €\nDate : 19/11/2026\n", encoding="utf-8")
        c["attachments"].append("../sample-claim/devis-2.txt")
    s = _with(kit, "CLM-SYN-001", mutate)
    sig = signals(s)["conflicting_estimates"]
    assert set(sig.evidence_ids) == {"ev-pdf-repair-estimate-amount", "ev-pdf-devis-2-amount"}
    assert sig.category == "inconsistency"
    assert s.fraud.score == 0                              # two quotes are normal practice, not a fraud indicator


def test_declaration_dates(kit, tmp_path):
    raw = json.loads(SAMPLE_CLAIM_FILE.read_text())
    path = kit / "sample-claim" / "claim.json"
    raw["declared_at"] = "2026-11-10T09:00:00Z"                 # before the 2026-11-17 incident
    path.write_text(json.dumps(raw))
    assert signals(assessed(path))["declaration_before_incident"].strength == "strong"
    raw["declared_at"] = "2027-01-05T09:00:00Z"                 # 49 days after
    path.write_text(json.dumps(raw))
    late = signals(assessed(path))["late_declaration"]
    assert late.strength == "weak" and "49 jours" in late.explanation


def test_low_confidence_values_never_create_signals():
    base = extract_from_file(CLAIMS_FILE, "CLM-SYN-003").store.model_dump(mode="json")
    for ev in base["evidences"]:
        if ev["evidence_id"] in ("ev-pdf-repair-estimate-amount", "ev-pdf-repair-estimate-date"):
            ev["confidence"] = 0.5
    s = assess(parse_store_or_raise(base))
    assert s.consistency.details == []
    assert risk_level(s.fraud) == "unknown"            # the checks could not run on reliable values


def test_fraud_refuses_to_run_before_consistency():
    store = extract_from_file(CLAIMS_FILE, "CLM-SYN-001").store
    with pytest.raises(StageOrderError):
        fraud.aggregate(store)


def test_not_assessed_fraud_is_unknown_risk():
    store = extract_from_file(CLAIMS_FILE, "CLM-SYN-001").store
    assert store.fraud.assessed is False and risk_level(store.fraud) == "unknown"


def test_assessed_store_is_contract_conformant(official_schema):
    import jsonschema
    for cid in ["CLM-SYN-001", "CLM-SYN-002", "CLM-SYN-003", "CLM-SYN-004"]:
        jsonschema.Draft202012Validator(official_schema).validate(assessed(CLAIMS_FILE, cid).model_dump(mode="json"))


# --- estimate relevance (CLM-SYN-004 root cause) -------------------------------------------------

def test_unrelated_estimate_is_reported_and_not_compared_with_the_declared_amount():
    """SYN-004 declares an engine failure; its only estimate repairs a wing and a door."""
    s = assessed(CLAIMS_FILE, "CLM-SYN-004")
    sig = signals(s)
    # one fact (a quote for another event) is reported once, as an inconsistency ...
    assert list(sig) == ["estimate_unrelated_to_declared_event"]
    assert sig["estimate_unrelated_to_declared_event"].category == "inconsistency"
    assert sig["estimate_unrelated_to_declared_event"].evidence_ids == ["ev-form-incident-type", "ev-pdf-repair-estimate-zone"]
    assert "2026-11-18" in sig["estimate_unrelated_to_declared_event"].explanation
    # ... and its amount and date are not turned into further signals (no double counting)
    assert "amount_mismatch" not in sig and "document_predates_incident" not in sig
    assert s.fraud.details == [] and s.fraud.score == 0
    assert risk_level(s.fraud) == "unknown"                    # nothing about the engine failure could be checked
    assert s.fraud.checks_skipped == ["declared_vs_estimate_amount: no estimate concerns the declared damage",
                                      "document_date_vs_incident: no dated document concerns the declared damage"]


def test_collision_with_an_engine_estimate_is_unrelated(kit):
    def mutate(c, k):
        (k / "sample-claim" / "devis-moteur.txt").write_text("Zone : moteur - embrayage\nTotal TTC : 1850 EUR\nDate : 18/11/2026\n")
        c["attachments"][1] = "../sample-claim/devis-moteur.txt"
    assert "estimate_unrelated_to_declared_event" in signals(_with(kit, "CLM-SYN-001", mutate))


def test_estimate_with_unrecognised_parts_is_neither_related_nor_unrelated(kit):
    def mutate(c, k):
        (k / "sample-claim" / "devis-x.txt").write_text("Zone : element divers\nTotal TTC : 1850 EUR\nDate : 18/11/2026\n")
        c["attachments"][1] = "../sample-claim/devis-x.txt"
    s = _with(kit, "CLM-SYN-001", mutate)
    assert s.consistency.details == []                         # no signal, and no confirmation either


def test_risk_basis_explains_every_band():
    from vericlaim.fraud import risk_basis
    assert risk_basis(assessed(CLAIMS_FILE, "CLM-SYN-001").fraud).endswith("all checks ran")
    assert "checks could not run" in risk_basis(assessed(CLAIMS_FILE, "CLM-SYN-002").fraud)
    assert "2 corroborating strong indicators" in risk_basis(assessed(CLAIMS_FILE, "CLM-SYN-003").fraud)
