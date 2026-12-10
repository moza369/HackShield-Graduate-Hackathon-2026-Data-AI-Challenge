"""Fraud-risk aggregator: explainable, deterministic, never an accusation.

Runs after the consistency auditor and reads only the EvidenceStore.

Three levels are kept apart
---------------------------
1. **Document inconsistency** - the pieces disagree (a quote for another event,
   two different quotes, a declared amount below the quote). Reported and cited,
   NOT counted: an honest mistake explains it as well as bad faith.
2. **Suspicious indicator** - a recognised fraud pattern about the claimed
   damage. Counted:

       indicator                     strength  weight
       amount_mismatch               strong    0.40   claim inflated beyond the documented repair
       document_predates_incident    strong    0.40   repair document for the claimed damage dated
                                                      before the incident (pre-existing damage)
       declaration_before_incident   strong    0.40   claim declared before the incident happened
       late_declaration              weak      0.10   reported more than 30 days later

3. **Supported suspicion** - at least two independent strong indicators that
   converge. Only this reaches ``high``. It justifies a fraud investigation
   (clause C-04); it is still not proof.

Score and band
--------------
``score = min(1, sum of indicator weights)``; the band is a function of the
score alone (no later stage overrides it):

    high     score >= 0.80   two or more strong indicators corroborate each other
    medium   score >= 0.40   one strong indicator, not corroborated
    low      score <  0.40   and every check ran
    unknown  score <  0.40   and a check could not run (missing piece, or no
                             document concerns the declared damage), or fraud
                             was not assessed

A ``low`` therefore always means "checked and found nothing", never "could not
check". Missing or unreadable pieces are never indicators (clause C-03), and
description wording is not used (keyword lists overfit the official cases).
"""

from __future__ import annotations

from typing import Literal

from .consistency import (SUSPICIOUS, comparable_document_dates, comparable_estimates, declared_amounts,
                          estimate_amounts, incident_dates)
from .schemas import EvidenceStore, Fraud

STRONG_WEIGHT, WEAK_WEIGHT = 0.40, 0.10
HIGH_THRESHOLD, MEDIUM_THRESHOLD = 0.80, 0.40

RiskLevel = Literal["low", "medium", "high", "unknown"]


class StageOrderError(RuntimeError):
    """Raised when a stage runs before the stage it depends on."""


def aggregate(store: EvidenceStore) -> Fraud:
    if not store.consistency.assessed:
        raise StageOrderError("fraud aggregation needs the consistency audit to have run")

    checks_run, checks_skipped = [], []
    if not declared_amounts(store) or not estimate_amounts(store):
        checks_skipped.append("declared_vs_estimate_amount: declared amount or estimate total missing")
    elif not comparable_estimates(store):
        checks_skipped.append("declared_vs_estimate_amount: no estimate concerns the declared damage")
    else:
        checks_run.append("declared_vs_estimate_amount")
    if not incident_dates(store):
        checks_skipped.append("document_date_vs_incident: incident date missing")
    elif not comparable_document_dates(store):
        checks_skipped.append("document_date_vs_incident: no dated document concerns the declared damage")
    else:
        checks_run.append("document_date_vs_incident")

    indicators = [s.model_copy(update={"weight": STRONG_WEIGHT if s.strength == "strong" else WEAK_WEIGHT})
                  for s in store.consistency.details if s.category == SUSPICIOUS]
    inconsistencies = [s for s in store.consistency.details if s.category != SUSPICIOUS]
    score = round(min(1.0, sum(s.weight for s in indicators)), 4)

    texts = [f"Indicateur suspect '{s.name}' (+{s.weight:.2f}) : {s.explanation} Ce n'est pas une preuve de fraude."
             for s in indicators]
    if not indicators:
        texts.append("Aucun indicateur suspect parmi les controles executes."
                     + (f" Controles non executes : {'; '.join(checks_skipped)}." if checks_skipped else ""))
    texts += [f"Incoherence documentaire '{s.name}' (non comptee comme indicateur de fraude) : {s.explanation}"
              for s in inconsistencies]
    return Fraud(score=score, signals=texts, details=indicators, assessed=True,
                 checks_run=checks_run, checks_skipped=checks_skipped)


def risk_level(fraud: Fraud) -> RiskLevel:
    """The single mapping from score (and check completeness) to a risk band."""
    if not fraud.assessed:
        return "unknown"
    if fraud.score >= HIGH_THRESHOLD:
        return "high"
    if fraud.score >= MEDIUM_THRESHOLD:
        return "medium"
    return "unknown" if fraud.checks_skipped else "low"


def risk_basis(fraud: Fraud) -> str:
    """One sentence saying why ``risk_level`` returned its band."""
    if not fraud.assessed:
        return "fraud not assessed"
    level = risk_level(fraud)
    strong = [s.name for s in fraud.details if s.strength == "strong"]
    if level == "high":
        return f"score {fraud.score:.2f}: {len(strong)} corroborating strong indicators ({', '.join(strong)})"
    if level == "medium":
        return f"score {fraud.score:.2f}: one strong indicator, not corroborated ({', '.join(strong)})"
    if level == "unknown":
        return f"score {fraud.score:.2f}: no strong indicator, but checks could not run ({'; '.join(fraud.checks_skipped)})"
    return f"score {fraud.score:.2f}: no strong indicator; all checks ran"
