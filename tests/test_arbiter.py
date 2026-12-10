"""Blind arbiter and decision gate."""

import ast
import inspect
import json
import shutil
from pathlib import Path

import jsonschema
import pytest

from conftest import CLAIMS_FILE, ROOT, official_claims, write_claims
from vericlaim import arbiter
from vericlaim.arbiter import decide
from vericlaim.citations import Conclusion
from vericlaim.decision import Decision
from vericlaim.errors import ErrorState, IssueCode
from vericlaim.extraction import extract_from_file
from vericlaim.pipeline import assess, process
from vericlaim.schemas import parse_store_or_raise

EXPECTED = {e["claim_id"]: e for e in json.loads((ROOT / "data/synthetic-dataset/expected-results.json").read_text())}
CLAUSES = frozenset({"C-01", "C-02", "C-03", "C-04", "C-05"})

# Fields where the honest output differs from expected-results.json, and why.
# CLM-SYN-004: the only document is a body-repair estimate (left wing + door) for another event,
# attached to an engine-failure claim. It documents nothing about the claimed damage, so no fraud
# check about that damage can run: risk "unknown" (not "low", which would mean "checked, nothing
# found"). The refusal under C-02 is unaffected.
KNOWN_DEVIATIONS = {("CLM-SYN-004", "fraud_risk"): "unknown"}


@pytest.fixture(scope="module")
def official():
    return {cid: process(CLAIMS_FILE, cid) for cid in EXPECTED}


# --- the four official outcomes -------------------------------------------------------------

@pytest.mark.parametrize("cid", sorted(EXPECTED))
def test_official_outcome(official, cid):
    d, exp = official[cid].decision, EXPECTED[cid]
    assert d.decision == exp["coverage_decision"]
    assert d.route == exp["route"]
    assert d.fraud_risk == KNOWN_DEVIATIONS.get((cid, "fraud_risk"), exp["fraud_risk"])
    assert set(exp["required_citations"]) <= set(d.citations)
    assert d.validation.valid and d.rejected is None
    assert d.needs_human_review == (d.route != "automatic")


def test_syn_001_eligible_amount_applies_the_deductible(official):
    d = official["CLM-SYN-001"].decision
    assert d.eligible_amount_eur == 1550.0
    assert "1850" in d.explanation and "300" in d.explanation and "1550" in d.explanation
    assert d.confidence >= 0.7
    assert [c.kind for c in d.conclusions] == ["peril_covered", "coverage_period", "damage_documented", "eligible_amount"]
    # the photo is not analysed: it is never cited as support, and the decision says so
    assert not any(c.startswith("ev-image-") for concl in d.conclusions for c in concl.citations)
    assert d.visual_check == "not_analysed"
    assert "photos jointes n'ont pas ete analysees" in d.explanation


def test_syn_002_routes_missing_repair_evidence_without_suspicion(official):
    d = official["CLM-SYN-002"].decision
    assert d.review_reasons == ["no_repair_estimate"]
    assert d.fraud_score == 0 and d.fraud_risk == "unknown"
    assert "ne prouve pas une fraude" in d.explanation


def test_syn_003_fraud_review_cites_both_contradictions_and_accuses_no_one(official):
    d = official["CLM-SYN-003"].decision
    assert {"amount_mismatch", "document_predates_incident"} == set(d.review_reasons)
    assert {"ev-form-declared-amount", "ev-pdf-repair-estimate-amount",
            "ev-form-incident-date", "ev-pdf-repair-estimate-date"} <= set(d.citations)
    assert d.eligible_amount_eur is None
    assert "n'est pas une preuve de fraude" in d.explanation


def test_syn_004_unrelated_estimate_is_an_inconsistency_not_a_fraud_indicator(official):
    r = official["CLM-SYN-004"]
    d = r.decision
    assert (d.decision, d.route, d.eligible_amount_eur) == ("not_covered", "automatic", 0.0)
    assert [(s.name, s.category) for s in r.store.consistency.details] == [
        ("estimate_unrelated_to_declared_event", "inconsistency")]
    assert r.store.fraud.details == [] and d.fraud_score == 0.0
    assert d.fraud_risk == "unknown"
    assert "no estimate concerns the declared damage" in d.fraud_risk_basis
    assert "incoherence(s) documentaire(s)" in d.explanation
    assert "aucune revue fraude n'est ouverte" in d.explanation


@pytest.mark.parametrize("cid", sorted(EXPECTED))
def test_reported_risk_is_always_the_band_of_the_score(official, cid):
    from vericlaim.fraud import risk_level
    r = official[cid]
    assert r.decision.fraud_risk == risk_level(r.store.fraud)
    assert r.decision.fraud_score == r.store.fraud.score


def test_no_rule_can_override_the_risk_band(tmp_path):
    """Across every perturbation, the reported band equals the band of the score."""
    import shutil
    from vericlaim import evaluate
    from vericlaim.fraud import risk_level

    assert "risk_override" not in (ROOT / "vericlaim" / "arbiter.py").read_text()
    for i, p in enumerate(evaluate.PERTURBATIONS):
        kit = tmp_path / f"k{i}" / "data"
        shutil.copytree(ROOT / "data" / "synthetic-dataset", kit / "synthetic-dataset")
        shutil.copytree(ROOT / "data" / "sample-claim", kit / "sample-claim")
        r = process(p["apply"](kit), evaluate.base_claim_id())
        if r.store is not None:
            assert r.decision.fraud_risk == risk_level(r.store.fraud), p["name"]


def test_every_citation_exists_in_the_store_the_arbiter_saw(official):
    for r in official.values():
        ids = r.store.ids()
        for c in r.decision.citations:
            assert c in ids or c in CLAUSES, c


# --- blindness ----------------------------------------------------------------------------------

def test_arbiter_signature_takes_only_store_and_clause_ids():
    assert list(inspect.signature(decide).parameters) == ["store", "clause_ids"]


def test_arbiter_modules_cannot_reach_raw_pieces():
    forbidden = {"os", "io", "pathlib", "shutil", "json", "open", "subprocess", "urllib", "requests",
                 "vericlaim.ingest", "vericlaim.attachments", "vericlaim.extraction", "vericlaim.agents"}
    for mod in ("arbiter", "decision", "blind", "fraud", "consistency"):
        tree = ast.parse((ROOT / "vericlaim" / f"{mod}.py").read_text())
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                names.add(("vericlaim." if node.level else "") + (node.module or ""))
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "open":
                names.add("open")
        assert not {n for n in names if any(n == f or n.startswith(f + ".") for f in forbidden)}, (mod, names)


def test_arbiter_store_carries_no_file_paths(official):
    for r in official.values():
        assert not any({"path", "declared_paths"} & set(e.attributes) for e in r.store.evidences)


def test_same_decision_with_raw_files_deleted(kit):
    claims_path = kit / "synthetic-dataset" / "claims.json"
    before = process(claims_path, "CLM-SYN-001")
    frozen = json.dumps(before.store.model_dump(mode="json"))
    clause_ids = frozenset(before.extraction.clause_ids)
    shutil.rmtree(kit)                                       # every raw piece is gone
    assert not claims_path.exists()
    after = decide(parse_store_or_raise(json.loads(frozen)), clause_ids)
    assert after.model_dump() == before.decision.model_dump()


# --- refused inputs -------------------------------------------------------------------------------

def test_extraction_stage_store_is_refused():
    store = extract_from_file(CLAIMS_FILE, "CLM-SYN-001").store   # assessed=False
    d = decide(store, CLAUSES)
    assert d.route == "human_review" and d.decision == "undetermined"
    assert d.review_reasons == ["store_not_assessed"] and d.error_state is ErrorState.NEEDS_HUMAN_REVIEW
    assert d.citations == [] and d.fraud_risk == "unknown" and d.fraud_score is None


def test_store_with_file_paths_is_refused():
    store = assess(extract_from_file(CLAIMS_FILE, "CLM-SYN-001").store)    # assessed but not blinded
    d = decide(store, CLAUSES)
    assert d.review_reasons == ["arbiter_input_not_blind"]


def test_malformed_clause_ids_are_refused(official):
    d = decide(official["CLM-SYN-001"].store, frozenset({"C-01", "clause five"}))
    assert d.review_reasons == ["invalid_clause_ids"]


def test_non_store_input_is_rejected():
    with pytest.raises(TypeError):
        decide({"claim_id": "X"}, CLAUSES)


# --- the gate: invalid decisions never leave -------------------------------------------------------

def test_unverified_clause_cannot_be_cited(official):
    """C-05 missing from the verified set: the deductible clause cannot be cited,
    so the covered decision fails support and goes to a human."""
    d = decide(official["CLM-SYN-001"].store, CLAUSES - {"C-05"})
    assert d.error_state is ErrorState.CITATION_INVALID and d.route == "human_review"
    assert IssueCode.MISSING_CLAUSE_SUPPORT in {i.code for i in d.validation.issues}
    assert d.rejected["decision"] == "covered"
    assert "C-05" not in d.citations


def test_fabricated_evidence_id_is_rejected(monkeypatch, official):
    real = arbiter._decide
    def forging(store, clause_ids):
        d = real(store, clause_ids)
        return d.model_copy(update={"citations": d.citations + ["ev-pdf-invented-invoice"]})
    monkeypatch.setattr(arbiter, "_decide", forging)
    d = decide(official["CLM-SYN-001"].store, CLAUSES)
    assert d.error_state is ErrorState.CITATION_INVALID and d.decision == "undetermined"
    assert d.eligible_amount_eur is None and d.citations == []
    assert [i.evidence_id for i in d.validation.issues if i.code is IssueCode.UNKNOWN_EVIDENCE] == ["ev-pdf-invented-invoice"]
    assert d.rejected["eligible_amount_eur"] == 1550.0           # the rejected output stays observable


def test_padded_citations_do_not_support_a_contradiction(monkeypatch, official):
    def padding(store, clause_ids):
        ids = [e.evidence_id for e in store.evidences[:3]]
        return Decision(claim_id=store.claim_id, decision="undetermined", route="fraud_review",
                        fraud_risk="high", citations=ids + ["C-04"], confidence=1, needs_human_review=True,
                        explanation="padded", error_state=ErrorState.NEEDS_HUMAN_REVIEW,
                        conclusions=[Conclusion(kind="amount_contradiction", citations=ids)])
    monkeypatch.setattr(arbiter, "_decide", padding)
    d = decide(official["CLM-SYN-003"].store, CLAUSES)
    assert d.error_state is ErrorState.CITATION_INVALID
    assert IssueCode.MISSING_SUPPORT in {i.code for i in d.validation.issues}


def test_stated_amount_must_match_evidence(monkeypatch, official):
    real = arbiter._decide
    def inflating(store, clause_ids):
        d = real(store, clause_ids)
        concl = [c.model_copy(update={"expected": {"amount_eur": 18500, "deductible_eur": 300}})
                 if c.kind == "eligible_amount" else c for c in d.conclusions]
        return d.model_copy(update={"conclusions": concl, "eligible_amount_eur": 18200.0})
    monkeypatch.setattr(arbiter, "_decide", inflating)
    d = decide(official["CLM-SYN-001"].store, CLAUSES)
    assert d.error_state is ErrorState.CITATION_INVALID
    assert IssueCode.VALUE_MISMATCH in {i.code for i in d.validation.issues}


def test_weak_key_evidence_blocks_automatic_route(official):
    data = official["CLM-SYN-001"].store.model_dump(mode="json")
    for ev in data["evidences"]:
        if ev["evidence_id"] == "ev-policy-deductible":
            ev["confidence"] = 0.6
    d = decide(parse_store_or_raise(data), CLAUSES)
    assert d.route == "human_review" and "low_confidence:ev-policy-deductible" in d.review_reasons


def test_decision_model_refuses_incoherent_outputs():
    base = dict(claim_id="X", fraud_risk="low", confidence=1, explanation="x")
    with pytest.raises(ValueError):
        Decision(decision="undetermined", route="automatic", needs_human_review=False, **base)
    with pytest.raises(ValueError):
        Decision(decision="covered", route="automatic", needs_human_review=False, **base)   # no amount
    with pytest.raises(ValueError):
        Decision(decision="undetermined", route="human_review", needs_human_review=True, **base)  # no error state
    with pytest.raises(ValueError):
        Decision(decision="covered", route="human_review", needs_human_review=False,
                 eligible_amount_eur=1, error_state="needs_human_review", **base)


def test_decision_has_the_fields_results_expectations_requires(official):
    d = official["CLM-SYN-001"].decision.model_dump(mode="json")
    for field in ["claim_id", "decision", "route", "fraud_score", "fraud_signals", "eligible_amount_eur",
                  "citations", "confidence", "needs_human_review", "explanation"]:
        assert field in d
