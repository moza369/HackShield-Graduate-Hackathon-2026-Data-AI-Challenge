"""Blind arbiter: deterministic decision from the EvidenceStore alone.

``decide(store, clause_ids)`` receives a validated, assessed, blind
EvidenceStore and the set of clause ids verified in the contract. It never
receives a file path, a document, an image or the claim JSON, and this module
imports nothing that could read one.

Clause roles are read from the contract evidence already in the store (clause
title + text), restricted to the verified ``clause_ids``. No clause number is
written in this file; a role the contract does not provide means there is
nothing to cite, so the claim goes to a human.

Rules, first decisive answer wins (``rule_path`` records every step):

    R0  input refused: store not assessed, not blind, or bad clause ids -> human review
    R1  any evidence carrying an error_state (missing / unreadable piece,
        invalid field, unknown policy, failed agent ...)               -> human review  (evidence clause)
    R2  declared peril excluded by the contract                        -> not covered   (exclusion clause)
        peril known but its coverage absent from the policy            -> not covered   (coverage clause)
        peril with no coverage rule in the contract                    -> human review
    R3  incident outside the policy period                             -> not covered   (coverage clause)
    R4  no repair estimate amount in the dossier                       -> human review  (evidence clause)
    R5  strong suspicious indicator (C-04) or fraud score >= 0.80      -> fraud review  (fraud clause)
        (a document inconsistency alone never opens a fraud review)
    R6  non-conclusive inconsistency, or key evidence confidence < 0.7 -> human review
    R7  damage not documented: no estimate zone whose repaired parts fit the declared peril
        (photos are not analysed, so they cannot fill this gap)       -> human review
    R8  otherwise covered: eligible = estimate total - deductible, floored at 0 (deductible clause)

The fraud risk band is always ``fraud.risk_level(store.fraud)``; no rule
overrides it. A refused claim can therefore show a high risk: the refusal is
contractual, the signals stay visible for audit, and no fraud review is opened
because no indemnity can be paid.

Every outcome lists ``conclusions`` with the evidence each relies on; the
decision gate (``decision.finalize``) rejects any decision whose citations do
not exist or do not support those conclusions.
"""

from __future__ import annotations

import re
from typing import Optional

from .blind import leaks
from .citations import Conclusion
from .consistency import estimate_amounts, estimate_relation
from .decision import Decision, finalize
from .errors import ErrorState
from .fraud import HIGH_THRESHOLD, risk_basis, risk_level
from .schemas import CLAUSE_ID_RE, Evidence, EvidenceStore, SourceType
from .textparse import normalize_text

# declared peril -> coverage key it needs in the policy
PERIL_COVERAGE = {"collision": "collision_damage", "theft": "theft", "glass": "glass"}
KEY_EVIDENCE_MIN_CONFIDENCE = 0.7
ERROR_PRIORITY = [ErrorState.INVALID_INPUT, ErrorState.LOW_QUALITY, ErrorState.EXTRACTION_FAILED]


# --- clause roles, read from the contract evidence in the store ---------------------

def clause_roles(store: EvidenceStore, clause_ids: frozenset[str]) -> dict[str, str]:
    """role -> clause id. Roles: coverage:<peril>, exclusion:<peril>, evidence,
    fraud_review, deductible. The first clause matching a role wins."""
    roles: dict[str, str] = {}
    for e in store.by_source(SourceType.CONTRACT):
        cid = e.attributes.get("clause_id")
        if cid not in clause_ids:
            continue
        title = normalize_text(str(e.attributes.get("title", "")))
        text = normalize_text(e.claim)
        found: list[str] = []
        if re.search(r"mechanical|panne mecanique", title) and "exclu" in text:
            found.append("exclusion:mechanical_failure")
        elif re.search(r"collision", title):
            found.append("coverage:collision")
        elif re.search(r"\btheft\b|\bvol\b", title):
            found.append("coverage:theft")
        elif re.search(r"\bglass\b|bris de glace", title):
            found.append("coverage:glass")
        if re.search(r"evidence|justificati|pieces", title):
            found.append("evidence")
        if re.search(r"fraud", title):
            found.append("fraud_review")
        if re.search(r"deductible|franchise", title):
            found.append("deductible")
        for role in found:
            roles.setdefault(role, cid)
    return roles


# --- small readers --------------------------------------------------------------------

def _first(store: EvidenceStore, key: str, **match) -> Optional[Evidence]:
    for e in store.evidences:
        if e.attributes.get(key) is not None and all(e.attributes.get(k) == v for k, v in match.items()):
            return e
    return None


def _policy_ev(store: EvidenceStore, key: str) -> Optional[Evidence]:
    return next((e for e in store.by_source(SourceType.CONTRACT) if e.attributes.get(key) is not None), None)


def _confidence(store: EvidenceStore, citations: list[str]) -> float:
    confs = [store.get(c).confidence for c in citations if store.get(c) is not None]
    return round(min(confs), 3) if confs else 0.0


class _Builder:
    def __init__(self, store: EvidenceStore, clause_ids: frozenset[str]):
        self.store, self.clause_ids = store, clause_ids
        self.path: list[str] = []

    def decision(self, *, decision: str, route: str, citations: list, conclusions: list[Conclusion],
                 explanation: str, error_state: Optional[ErrorState] = None, eligible: Optional[float] = None,
                 reasons: Optional[list[str]] = None) -> Decision:
        fraud = self.store.fraud
        cites = list(dict.fromkeys(c for c in citations if c))
        risk, basis = risk_level(fraud), risk_basis(fraud)
        return Decision(
            claim_id=self.store.claim_id, decision=decision, route=route,
            fraud_score=fraud.score if fraud.assessed else None, fraud_risk=risk, fraud_risk_basis=basis,
            fraud_signals=fraud.signals if fraud.assessed else [], eligible_amount_eur=eligible,
            citations=cites, confidence=_confidence(self.store, cites), needs_human_review=route != "automatic",
            explanation=explanation, error_state=error_state, review_reasons=reasons or [],
            conclusions=conclusions, rule_path=list(self.path), visual_check=visual_check(self.store))


def _system_review(store: EvidenceStore, reason: str, explanation: str, path: list[str]) -> Decision:
    return Decision(claim_id=store.claim_id, decision="undetermined", route="human_review",
                    fraud_score=None, fraud_risk="unknown", fraud_signals=[], citations=[], confidence=0.0,
                    needs_human_review=True, explanation=explanation, error_state=ErrorState.NEEDS_HUMAN_REVIEW,
                    review_reasons=[reason], rule_path=path)


# --- the arbiter -----------------------------------------------------------------------------

def decide(store: EvidenceStore, clause_ids: frozenset[str]) -> Decision:
    """Decide from the store alone, then pass the decision through the gate."""
    if not isinstance(store, EvidenceStore):
        raise TypeError("the arbiter accepts only a validated EvidenceStore")
    clause_ids = frozenset(clause_ids)
    return finalize(_decide(store, clause_ids), store, clause_ids)


def _decide(store: EvidenceStore, clause_ids: frozenset[str]) -> Decision:
    b = _Builder(store, clause_ids)

    # R0 -- refuse an input the arbiter must not decide on ------------------------------
    if any(not isinstance(c, str) or not CLAUSE_ID_RE.match(c) for c in clause_ids):
        return _system_review(store, "invalid_clause_ids", "Identifiants de clauses invalides : aucune decision.",
                              ["R0 entree refusee : identifiants de clauses invalides"])
    if not store.fraud.assessed or not store.consistency.assessed:
        return _system_review(store, "store_not_assessed",
                              "Le dossier n'a pas ete audite (coherence / fraude non evaluees) : aucune decision automatique.",
                              ["R0 entree refusee : fraude ou coherence non evaluee"])
    if leaks(store):
        return _system_review(store, "arbiter_input_not_blind",
                              "Le dossier transmis a l'arbitre contient des references a des pieces brutes : refus.",
                              ["R0 entree refusee : chemins de fichiers presents"])
    b.path.append("R0 entree : dossier valide, audite et aveugle")

    roles = clause_roles(store, clause_ids)
    evidence_clause = roles.get("evidence")

    # R1 -- any extraction / input problem blocks an automatic decision --------------------
    problems = [e for e in store.evidences if "error_state" in e.attributes]
    if problems:
        states = {ErrorState(e.attributes["error_state"]) for e in problems}
        state = next(s for s in ERROR_PRIORITY if s in states) if states & set(ERROR_PRIORITY) else ErrorState.NEEDS_HUMAN_REVIEW
        ids = [e.evidence_id for e in problems]
        b.path.append(f"R1 pieces ou champs inexploitables : oui ({', '.join(ids)})")
        return b.decision(
            decision="undetermined", route="human_review", citations=ids + [evidence_clause],
            conclusions=[Conclusion(kind="missing_evidence", citations=ids + [evidence_clause])],
            explanation="Dossier incomplet ou partiellement illisible : " + " ".join(e.claim for e in problems)
                        + f" Une piece manquante ne prouve pas une fraude ({evidence_clause or 'clause de preuve absente'}).",
            error_state=state, reasons=list(dict.fromkeys(_problem_code(e) for e in problems)))
    b.path.append("R1 pieces ou champs inexploitables : non")

    # R2 -- peril, exclusion and coverage ---------------------------------------------------
    type_ev = _first(store, "incident_type")
    coverage_ev = _policy_ev(store, "coverage")
    if type_ev is None or coverage_ev is None:
        missing = [n for n, v in (("type de sinistre", type_ev), ("garanties de la police", coverage_ev)) if v is None]
        b.path.append(f"R2 couverture non verifiable : {', '.join(missing)} absent(s)")
        cites = [e.evidence_id for e in (type_ev, coverage_ev, _first(store, "attachment_count")) if e]
        return b.decision(decision="undetermined", route="human_review", citations=cites,
                          conclusions=[Conclusion(kind="ambiguity_review", citations=cites)],
                          explanation=f"Couverture non verifiable ({', '.join(missing)} manquant).",
                          error_state=ErrorState.NEEDS_HUMAN_REVIEW, reasons=["coverage_unverifiable"])
    peril = str(type_ev.attributes["incident_type"]).strip().lower()
    coverage = [str(c) for c in coverage_ev.attributes["coverage"]]

    exclusion_clause = roles.get(f"exclusion:{peril}")
    if exclusion_clause:
        b.path.append(f"R2 exclusion : oui, '{peril}' exclu ({exclusion_clause})")
        cites = [type_ev.evidence_id, coverage_ev.evidence_id, exclusion_clause]
        return b.decision(
            decision="not_covered", route="automatic", citations=cites, eligible=0.0,
            conclusions=[Conclusion(kind="peril_excluded", citations=[type_ev.evidence_id, exclusion_clause])],
            explanation=f"Le sinistre declare ('{peril}') est exclu par la clause {exclusion_clause}. "
                        "Aucune indemnite n'est due." + _observed(store))

    needed = PERIL_COVERAGE.get(peril)
    coverage_clause = roles.get(f"coverage:{peril}")
    if needed is None or coverage_clause is None:
        b.path.append(f"R2 aucune regle de couverture pour '{peril}' dans le contrat")
        cites = [type_ev.evidence_id, coverage_ev.evidence_id]
        return b.decision(decision="undetermined", route="human_review", citations=cites,
                          conclusions=[Conclusion(kind="ambiguity_review", citations=cites)],
                          explanation=f"Le contrat ne contient aucune clause de couverture pour un sinistre '{peril}' : "
                                      "examen par un gestionnaire.",
                          error_state=ErrorState.NEEDS_HUMAN_REVIEW, reasons=["no_coverage_rule_for_peril"])
    if needed not in coverage:
        b.path.append(f"R2 garantie '{needed}' absente de la police")
        cites = [type_ev.evidence_id, coverage_ev.evidence_id, coverage_clause]
        return b.decision(
            decision="not_covered", route="automatic", citations=cites, eligible=0.0,
            conclusions=[Conclusion(kind="coverage_absent", citations=cites)],
            explanation=f"La police ne comprend pas la garantie '{needed}' requise pour un sinistre '{peril}' "
                        f"({coverage_clause})." + _observed(store))
    b.path.append(f"R2 peril '{peril}' couvert par la garantie '{needed}' ({coverage_clause})")

    # R3 -- policy period ----------------------------------------------------------------------
    date_ev, period_ev = _first(store, "incident_date"), _policy_ev(store, "effective_from")
    if date_ev is None or period_ev is None:
        b.path.append("R3 periode non verifiable")
        cites = [e.evidence_id for e in (date_ev, period_ev, type_ev) if e]
        return b.decision(decision="undetermined", route="human_review", citations=cites,
                          conclusions=[Conclusion(kind="ambiguity_review", citations=cites)],
                          explanation="Date du sinistre ou periode de la police indisponible.",
                          error_state=ErrorState.NEEDS_HUMAN_REVIEW, reasons=["period_unverifiable"])
    day = date_ev.attributes["incident_date"]
    start, end = period_ev.attributes["effective_from"], period_ev.attributes["effective_to"]
    period_cites = [date_ev.evidence_id, period_ev.evidence_id, coverage_clause]
    if not (start <= day <= end):
        b.path.append(f"R3 hors periode : {day} hors [{start}, {end}]")
        return b.decision(
            decision="not_covered", route="automatic", citations=period_cites, eligible=0.0,
            conclusions=[Conclusion(kind="coverage_period", citations=period_cites,
                                    expected={"incident_date": day, "effective_from": start})],
            explanation=f"Le sinistre du {day} est survenu hors de la periode de la police ({start} au {end}) : "
                        f"condition de la clause {coverage_clause} non remplie." + _observed(store))
    b.path.append(f"R3 periode : {day} dans [{start}, {end}]")

    # R4 -- repair evidence ------------------------------------------------------------------------
    estimates = estimate_amounts(store)
    if not estimates:
        att_ev = _first(store, "attachment_count")
        cites = [c for c in [att_ev.evidence_id if att_ev else None, evidence_clause] if c]
        cites += [e.evidence_id for e in store.evidences if e.attributes.get("attachment_status") == "ok"]
        cites += [e.evidence_id for e in store.evidences if e.attributes.get("visual_status")]
        b.path.append("R4 devis de reparation : absent du dossier")
        return b.decision(
            decision="undetermined", route="human_review", citations=cites,
            conclusions=[Conclusion(kind="incomplete_evidence",
                                    citations=[c for c in [att_ev.evidence_id if att_ev else None, evidence_clause] if c])],
            explanation="Aucun devis de reparation exploitable dans le dossier : le montant ne peut pas etre etabli. "
                        + ("Les photos jointes n'ont pas ete analysees automatiquement et ne remplacent pas un devis. "
                           if any(e.attributes.get("visual_status") for e in store.evidences) else "")
                        + f"Une piece manquante ne prouve pas une fraude ({evidence_clause}).",
            error_state=ErrorState.NEEDS_HUMAN_REVIEW, reasons=["no_repair_estimate"])
    b.path.append("R4 devis de reparation : present")

    # R5 -- material contradictions / fraud risk ---------------------------------------------------------
    strong = [s for s in store.consistency.details if s.strength == "strong" and s.category == "suspicious_indicator"]
    fraud_clause = roles.get("fraud_review")
    if strong or store.fraud.score >= HIGH_THRESHOLD:
        signal_ids = list(dict.fromkeys(i for s in (strong or store.fraud.details) for i in s.evidence_ids))
        kind_of = {"amount_mismatch": "amount_contradiction", "document_predates_incident": "date_contradiction",
                   "declaration_before_incident": "declaration_contradiction"}
        conclusions = [Conclusion(kind=kind_of[s.name], citations=s.evidence_ids) for s in strong if s.name in kind_of]
        conclusions.append(Conclusion(kind="fraud_review_required", citations=[c for c in [fraud_clause] if c]))
        b.path.append(f"R5 contradictions materielles : oui ({', '.join(s.name for s in strong) or 'score'}), "
                      f"score {store.fraud.score:.2f}")
        return b.decision(
            decision="undetermined", route="fraud_review",
            citations=signal_ids + [coverage_clause, fraud_clause], conclusions=conclusions,
            explanation="Contradictions materielles entre les pieces : " + " ".join(s.explanation for s in strong)
                        + f" La condition de coherence de la clause {coverage_clause} n'est pas etablie. "
                        f"Transmission en revue fraude ({fraud_clause}) ; un signal de risque n'est pas une preuve de fraude.",
            error_state=ErrorState.NEEDS_HUMAN_REVIEW, reasons=[s.name for s in strong] or ["fraud_score"])
    b.path.append(f"R5 contradictions materielles : non (score {store.fraud.score:.2f})")

    # R6 -- non-conclusive signals or weak key evidence -----------------------------------------
    weak = [s for s in store.consistency.details if s.strength == "weak"]
    estimate_ev = estimates[0]
    deductible_ev = _policy_ev(store, "deductible_eur")
    keys = [type_ev, coverage_ev, date_ev, period_ev, estimate_ev, deductible_ev]
    low = [e.evidence_id for e in keys if e is not None and e.confidence < KEY_EVIDENCE_MIN_CONFIDENCE]
    if weak or low or deductible_ev is None:
        kind_of = {"amount_below_estimate": "amount_contradiction", "conflicting_estimates": "amount_contradiction",
                   "late_declaration": "declaration_delay"}
        conclusions = [Conclusion(kind=kind_of.get(s.name, "ambiguity_review"), citations=s.evidence_ids) for s in weak]
        if low:
            conclusions.append(Conclusion(kind="ambiguity_review", citations=low))
        cites = [i for s in weak for i in s.evidence_ids] + low
        if deductible_ev is None:
            cites += [coverage_ev.evidence_id]
            conclusions.append(Conclusion(kind="ambiguity_review", citations=[coverage_ev.evidence_id]))
        reasons = [s.name for s in weak] + [f"low_confidence:{i}" for i in low] + (["deductible_unknown"] if deductible_ev is None else [])
        b.path.append(f"R6 ambiguite : oui ({', '.join(reasons)})")
        return b.decision(decision="undetermined", route="human_review", citations=cites, conclusions=conclusions,
                          explanation="Elements non concluants : " + "; ".join(
                              [s.explanation for s in weak] + [f"preuve {i} peu fiable" for i in low]
                              + (["franchise de la police inconnue"] if deductible_ev is None else []))
                          + ". Examen par un gestionnaire.",
                          error_state=ErrorState.NEEDS_HUMAN_REVIEW, reasons=reasons)
    b.path.append("R6 ambiguite : non")

    # R7 -- the damage must be documented by the estimate (photos are not analysed) -------------------------
    relation, zone_ev = estimate_relation(store, estimate_ev)
    images = [e for e in store.evidences if e.attributes.get("visual_status")]
    if relation != "related":
        cites = [estimate_ev.evidence_id, type_ev.evidence_id] + ([zone_ev.evidence_id] if zone_ev else []) \
            + [e.evidence_id for e in images]
        if relation == "unrelated":
            why = (f"le devis porte sur '{zone_ev.attributes['zone']}', sans rapport avec le sinistre declare "
                   f"('{peril}') : aucune piece ne documente le dommage declare")
        elif zone_ev is None:
            why = "le devis ne precise pas les pieces reparees"
        else:
            why = f"les pieces du devis ('{zone_ev.attributes['zone']}') ne peuvent pas etre rattachees au sinistre declare"
        b.path.append(f"R7 dommage documente : non ({why})")
        return b.decision(
            decision="undetermined", route="human_review", citations=cites,
            conclusions=[Conclusion(kind="ambiguity_review", citations=cites)],
            explanation=f"Le dommage declare n'est pas etabli par les pieces : {why}. "
                        + ("Les photos jointes n'ont pas ete analysees automatiquement et ne peuvent pas le confirmer : "
                           if images else "Aucune photo n'est jointe : ")
                        + "un gestionnaire doit verifier le dommage visuellement.",
            error_state=ErrorState.NEEDS_HUMAN_REVIEW,
            reasons=["repair_evidence_unrelated" if relation == "unrelated" else "visual_confirmation_required"])
    b.path.append(f"R7 dommage documente par le devis : '{zone_ev.attributes['zone']}'"
                  + (f" ; {len(images)} photo(s) non analysee(s), non utilisee(s) comme preuve" if images else ""))

    # R8 -- covered ------------------------------------------------------------------------------------------
    deductible_clause = roles.get("deductible")
    amount = float(estimate_ev.attributes["amount_eur"])
    deductible = float(deductible_ev.attributes["deductible_eur"])
    eligible = round(max(0.0, amount - deductible), 2)
    b.path.append(f"R8 couvert : {amount:g} - franchise {deductible:g} = {eligible:g} EUR")
    cites = [type_ev.evidence_id, coverage_ev.evidence_id, date_ev.evidence_id, period_ev.evidence_id,
             estimate_ev.evidence_id, zone_ev.evidence_id, deductible_ev.evidence_id, coverage_clause, deductible_clause]
    return b.decision(
        decision="covered", route="automatic", citations=cites, eligible=eligible,
        conclusions=[
            Conclusion(kind="peril_covered", citations=[type_ev.evidence_id, coverage_ev.evidence_id, coverage_clause],
                       expected={"incident_type": peril}),
            Conclusion(kind="coverage_period", citations=period_cites, expected={"incident_date": day}),
            Conclusion(kind="damage_documented", citations=[type_ev.evidence_id, zone_ev.evidence_id]),
            Conclusion(kind="eligible_amount",
                       citations=[c for c in [estimate_ev.evidence_id, deductible_ev.evidence_id, deductible_clause] if c],
                       expected={"amount_eur": amount, "deductible_eur": deductible}),
        ],
        explanation=f"Sinistre '{peril}' du {day} couvert ({coverage_clause}). Montant eligible : devis de {amount:g} EUR "
                    f"moins la franchise de {deductible:g} EUR ({deductible_clause}) = {eligible:g} EUR. "
                    f"Le dommage est etabli par le devis ('{zone_ev.attributes['zone']}')"
                    + (" ; les photos jointes n'ont pas ete analysees et ne servent pas de preuve." if images else "."))


def _problem_code(e: Evidence) -> str:
    """Short reason code for a problem evidence, e.g. 'attachment_missing',
    'form_invalid:incident.date', 'policy_not_found', 'extraction_ambiguous'."""
    a = e.attributes
    if a.get("agent"):
        return f"agent_failed:{a['agent']}"
    if a.get("visual_status") == "unusable":
        return f"image_{a.get('quality_status', 'unusable')}"
    if a.get("form_status"):
        return f"form_{a['form_status']}:{a.get('field', '?')}"
    for key, prefix in (("policy_status", "policy"), ("contract_status", "contract"),
                        ("extraction_status", "extraction"), ("attachment_status", "attachment")):
        if a.get(key):
            return f"{prefix}_{a[key]}"
    return str(a.get("error_state", "problem"))


def _observed(store: EvidenceStore) -> str:
    """What was observed beyond the refusal, by category, with the risk band it gives."""
    indicators = [d for d in store.consistency.details if d.category == "suspicious_indicator"]
    inconsistencies = [d for d in store.consistency.details if d.category != "suspicious_indicator"]
    if not indicators and not inconsistencies:
        return ""
    parts = []
    if inconsistencies:
        parts.append(f"{len(inconsistencies)} incoherence(s) documentaire(s) ("
                     + ", ".join(d.name for d in inconsistencies) + ")")
    if indicators:
        parts.append(f"{len(indicators)} indicateur(s) suspect(s) (" + ", ".join(d.name for d in indicators) + ")")
    return (" Par ailleurs : " + " et ".join(parts) + f" ; risque de fraude {risk_level(store.fraud)} "
            f"(score {store.fraud.score:.2f}). Ces elements sont conserves pour audit ; aucune revue fraude n'est "
            "ouverte puisqu'aucune indemnite ne peut etre versee.")


def visual_check(store: EvidenceStore) -> str:
    """'no_images' | 'unusable' (a photo failed quality) | 'not_analysed' (usable, not interpreted)."""
    states = [e.attributes["visual_status"] for e in store.evidences if e.attributes.get("visual_status")]
    # an attached image that could not even be opened (missing, unreadable, empty) is unusable, not absent
    states += ["unusable" for e in store.evidences
               if e.attributes.get("kind") == "image" and e.attributes.get("attachment_status") not in (None, "ok")]
    if not states:
        return "no_images"
    return "unusable" if "unusable" in states else "not_analysed"
