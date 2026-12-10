"""End-to-end perturbation scenarios (synthetic variants of the official cases).

Each scenario edits a disposable copy of the kit and runs the full pipeline.
None of these variants was used to tune a rule; they check generic behaviour.
"""

import json

import pytest

from conftest import SAMPLE_CLAIM_FILE, official_claims, write_claims
from vericlaim.errors import ErrorState
from vericlaim.pipeline import process


def run(kit, cid, mutate):
    claims = official_claims()
    c = next(x for x in claims if x["claim_id"] == cid)
    mutate(c, kit)
    return process(write_claims(kit, claims), cid).decision


def estimate(kit, name, body):
    (kit / "sample-claim" / name).write_text(body, encoding="utf-8")
    return f"../sample-claim/{name}"


# --- must stay covered -------------------------------------------------------------------------

def test_wording_alone_never_triggers_suspicion(kit):
    d = run(kit, "CLM-SYN-001", lambda c, k: c["incident"].update(
        description="Scraped against a pillar overnight in an underground car park, alleged by a neighbour."))
    assert (d.decision, d.route, d.eligible_amount_eur) == ("covered", "automatic", 1550.0)


def test_french_formatted_estimate_is_paid_correctly(kit):
    def mutate(c, k):
        c["attachments"][1] = estimate(k, "devis-fr.txt",
                                       "DEVIS\nZone : portière avant gauche\nTotal HT : 1 541,67 €\n"
                                       "Total TTC : 1 850,00 €\nDate : 18/11/2026\n")
    d = run(kit, "CLM-SYN-001", mutate)
    assert (d.decision, d.eligible_amount_eur) == ("covered", 1550.0)
    assert "ev-pdf-devis-fr-amount" in d.citations


def test_small_gap_between_declared_and_estimate_stays_covered(kit):
    d = run(kit, "CLM-SYN-001", lambda c, k: c.update(estimated_amount_eur=2000))
    assert (d.decision, d.eligible_amount_eur) == ("covered", 1550.0)


def test_estimate_below_deductible_is_covered_for_zero(kit):
    def mutate(c, k):
        c["attachments"] = [c["attachments"][0], estimate(k, "devis-petit.txt", "Zone : pare-chocs avant\nTotal TTC : 250 EUR\nDate : 21/11/2026\n")]
        c["estimated_amount_eur"] = 250
    d = run(kit, "CLM-SYN-002", mutate)              # policy 002: deductible 500
    assert (d.decision, d.route, d.eligible_amount_eur) == ("covered", "automatic", 0.0)


# --- coverage refusals --------------------------------------------------------------------------

def test_incident_after_policy_end_is_not_covered(kit):
    def mutate(c, k):
        c["incident"]["date"] = "2027-01-05"
        c["attachments"][1] = estimate(k, "devis-2027.txt", "Total TTC : 1850 EUR\nDate : 06/01/2027\n")
    d = run(kit, "CLM-SYN-001", mutate)
    assert (d.decision, d.route) == ("not_covered", "automatic")
    assert "C-01" in d.citations and "ev-policy-period" in d.citations


def test_collision_on_a_liability_only_policy_is_not_covered(kit):
    d = run(kit, "CLM-SYN-001", lambda c, k: c.update(policy_id="POL-SYN-AUTO-004"))
    assert (d.decision, d.route) == ("not_covered", "automatic")
    assert [c.kind for c in d.conclusions] == ["coverage_absent"]


# --- human review ----------------------------------------------------------------------------

def test_deleted_estimate_goes_to_review_without_fraud(kit):
    def mutate(c, k):
        (k / "sample-claim" / "repair-estimate.txt").unlink()
    d = run(kit, "CLM-SYN-001", mutate)
    assert (d.decision, d.route, d.error_state) == ("undetermined", "human_review", ErrorState.INVALID_INPUT)
    assert "C-03" in d.citations and d.fraud_risk == "unknown" and d.eligible_amount_eur is None


def test_unreadable_photo_goes_to_review(kit):
    def mutate(c, k):
        (k / "sample-claim" / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n broken")
        c["attachments"][0] = "../sample-claim/photo.png"
    d = run(kit, "CLM-SYN-001", mutate)
    assert d.route == "human_review" and d.error_state is ErrorState.LOW_QUALITY
    assert d.visual_check == "unusable"                  # attached but unreadable is not "no images"


def test_ambiguous_estimate_total_goes_to_review(kit):
    def mutate(c, k):
        c["attachments"][1] = estimate(k, "devis-double.txt", "Total TTC : 1 850,00 €\nTotal TTC : 2 850,00 €\nDate : 18/11/2026\n")
    d = run(kit, "CLM-SYN-001", mutate)
    assert d.route == "human_review" and d.error_state is ErrorState.EXTRACTION_FAILED


def test_invalid_incident_date_goes_to_review(kit):
    d = run(kit, "CLM-SYN-001", lambda c, k: c["incident"].update(date="2026-13-45"))
    assert d.route == "human_review" and d.error_state is ErrorState.INVALID_INPUT
    assert "ev-form-incident-date-invalid" in d.citations


def test_unknown_policy_goes_to_review(kit):
    d = run(kit, "CLM-SYN-001", lambda c, k: c.update(policy_id="POL-NOPE"))
    assert d.route == "human_review" and "ev-policy-not-found" in d.citations


def test_peril_without_a_contract_rule_goes_to_review(kit):
    def mutate(c, k):
        c["incident"].update(type="theft", description="Attempted theft, lock forced.")
        c["attachments"] = [estimate(k, "facture-serrure.txt", "Total TTC : 640 EUR\nDate : 21/11/2026\n")]
        c["estimated_amount_eur"] = 640
    d = run(kit, "CLM-SYN-001", mutate)              # policy covers theft, contract has no theft clause
    assert d.route == "human_review" and d.review_reasons == ["no_coverage_rule_for_peril"]


def test_declared_amount_well_below_estimate_goes_to_review(kit):
    d = run(kit, "CLM-SYN-001", lambda c, k: c.update(estimated_amount_eur=1000))
    assert d.route == "human_review" and d.review_reasons == ["amount_below_estimate"]


def test_sample_claim_without_type_and_unknown_policy_goes_to_review():
    d = process(SAMPLE_CLAIM_FILE).decision
    assert d.route == "human_review" and d.error_state is ErrorState.INVALID_INPUT
    assert {"ev-form-incident-type-missing", "ev-policy-not-found"} <= set(d.citations)


# --- fraud review ----------------------------------------------------------------------------

def test_estimate_dated_before_incident_goes_to_fraud_review(kit):
    d = run(kit, "CLM-SYN-001", lambda c, k: c["incident"].update(date="2026-11-20"))   # estimate dated 11-18
    assert (d.decision, d.route) == ("undetermined", "fraud_review")
    assert d.review_reasons == ["document_predates_incident"]
    assert "C-04" in d.citations


def test_inflated_claim_goes_to_fraud_review(kit):
    d = run(kit, "CLM-SYN-001", lambda c, k: c.update(estimated_amount_eur=5200))
    assert d.route == "fraud_review" and d.review_reasons == ["amount_mismatch"]
    assert d.fraud_risk == "medium"                     # one indicator: a reason to look, not corroborated


# --- pipeline failures never approve ------------------------------------------------------------

def test_malformed_claim_file_is_reviewed(kit):
    path = kit / "synthetic-dataset" / "claims.json"
    path.write_text("{ not json", encoding="utf-8")
    d = process(path, "CLM-SYN-001").decision
    assert d.route == "human_review" and d.error_state is ErrorState.INVALID_INPUT


def test_crashing_assessment_is_reviewed(monkeypatch):
    from vericlaim import consistency
    monkeypatch.setattr(consistency, "audit", lambda store: (_ for _ in ()).throw(RuntimeError("boom")))
    from conftest import CLAIMS_FILE
    r = process(CLAIMS_FILE, "CLM-SYN-001")
    assert r.decision.route == "human_review" and r.decision.error_state is ErrorState.EXTRACTION_FAILED
    assert [t.status for t in r.trace if t.step == "assessment"] == ["failed"]


@pytest.mark.parametrize("cid", ["CLM-SYN-001", "CLM-SYN-002", "CLM-SYN-003", "CLM-SYN-004"])
def test_no_extraction_problem_ever_ends_automatic(kit, cid):
    """Deleting every attachment of any official case never yields an automatic decision."""
    for f in (kit / "sample-claim").iterdir():
        if f.suffix in (".svg", ".txt"):
            f.unlink()
    d = process(kit / "synthetic-dataset" / "claims.json", cid).decision
    assert d.route != "automatic" and d.decision == "undetermined"


# --- visual evidence: an unanalysed photo is never confirmation ----------------------------------

def test_estimate_without_repaired_parts_needs_visual_confirmation(kit):
    def mutate(c, k):
        c["attachments"][1] = estimate(k, "devis-nu.txt", "Total TTC : 1850 EUR\nDate : 18/11/2026\n")
    d = run(kit, "CLM-SYN-001", mutate)
    assert d.route == "human_review" and d.review_reasons == ["visual_confirmation_required"]
    assert "ev-image-damage-left-side" in d.citations            # the photo is shown to the handler...
    assert "n'ont pas ete analysees" in d.explanation             # ...as unanalysed, not as proof


def test_same_dossier_without_photo_says_so(kit):
    def mutate(c, k):
        c["attachments"] = [estimate(k, "devis-nu.txt", "Total TTC : 1850 EUR\nDate : 18/11/2026\n")]
    d = run(kit, "CLM-SYN-001", mutate)
    assert d.review_reasons == ["visual_confirmation_required"] and d.visual_check == "no_images"
    assert "Aucune photo" in d.explanation


@pytest.mark.parametrize("name, size, color, status", [
    ("sombre.png", (640, 480), (4, 4, 4), "image_too_dark"),
    ("minuscule.png", (64, 64), (180, 40, 40), "image_too_small"),
    ("vide.png", (640, 480), (128, 128, 128), "image_low_detail"),
])
def test_poor_quality_photo_blocks_automatic_decision(kit, name, size, color, status):
    from PIL import Image
    Image.new("RGB", size, color).save(kit / "sample-claim" / name)
    d = run(kit, "CLM-SYN-001", lambda c, k: c["attachments"].__setitem__(0, f"../sample-claim/{name}"))
    assert d.route == "human_review" and d.error_state is ErrorState.LOW_QUALITY
    assert d.review_reasons == [status] and d.visual_check == "unusable"


def test_covered_decision_never_relies_on_a_photo(kit):
    from conftest import make_png
    make_png(kit / "sample-claim" / "photo.png", size=(640, 480))
    d = run(kit, "CLM-SYN-001", lambda c, k: c["attachments"].__setitem__(0, "../sample-claim/photo.png"))
    assert d.decision == "covered" and d.visual_check == "not_analysed"
    assert all(not c.startswith("ev-image-") for concl in d.conclusions for c in concl.citations)
