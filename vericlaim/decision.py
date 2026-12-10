"""Decision model and the validation gate every decision must pass.

``finalize(decision, store, clause_ids)`` is the only way a decision leaves the
arbiter stage:

* an automatic decision must cite evidence and clauses, every citation must
  exist (evidence in the store, clause in the verified contract), every stated
  conclusion must be supported by the evidence it cites, and each supporting
  evidence must have confidence >= 0.7;
* a review decision is validated the same way, without the confidence floor;
* a *system* review decision (bad arbiter input, not-assessed store) states no
  conclusion and may cite nothing;
* anything that fails is replaced by an ``undetermined`` / ``human_review``
  decision with ``error_state = citation_invalid``; the rejected decision and
  the structured issues are kept in ``rejected`` / ``validation`` so the
  failure stays observable.
"""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator

from .citations import CitationReport, Conclusion, validate_decision_citations
from .errors import ErrorState, EvidenceIssue, IssueCode
from .schemas import EvidenceStore

AUTOMATIC_MIN_CONFIDENCE = 0.7

DecisionValue = Literal["covered", "not_covered", "undetermined"]
Route = Literal["automatic", "human_review", "fraud_review"]


class Decision(BaseModel):
    claim_id: str
    decision: DecisionValue
    route: Route
    fraud_score: Optional[float] = Field(default=None, ge=0, le=1)
    fraud_risk: Literal["low", "medium", "high", "unknown"]
    fraud_risk_basis: Optional[str] = None
    fraud_signals: list[str] = Field(default_factory=list)
    eligible_amount_eur: Optional[float] = None
    currency: Literal["EUR"] = "EUR"
    citations: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    needs_human_review: bool
    explanation: str
    error_state: Optional[ErrorState] = None
    review_reasons: list[str] = Field(default_factory=list)
    conclusions: list[Conclusion] = Field(default_factory=list)
    rule_path: list[str] = Field(default_factory=list)
    # what the photos contributed: none of them is interpreted in this version
    visual_check: Optional[Literal["no_images", "not_analysed", "unusable"]] = None
    validation: Optional[CitationReport] = None
    rejected: Optional[dict[str, Any]] = None

    @model_validator(mode="after")
    def _coherent(self) -> "Decision":
        if self.needs_human_review != (self.route != "automatic"):
            raise ValueError("needs_human_review must be true exactly when the route is not automatic")
        if self.route == "automatic":
            if self.decision == "undetermined":
                raise ValueError("an automatic route needs a determined decision")
            if self.error_state is not None:
                raise ValueError("an automatic decision cannot carry an error state")
        else:
            if self.error_state is None:
                raise ValueError("a review route must name its error state")
        if self.decision == "covered" and self.eligible_amount_eur is None:
            raise ValueError("a covered decision needs an eligible amount")
        if self.decision != "covered" and self.eligible_amount_eur not in (None, 0, 0.0):
            raise ValueError("only a covered decision carries a positive eligible amount")
        return self

    @property
    def is_system_review(self) -> bool:
        return self.route != "automatic" and not self.conclusions and not self.citations


def finalize(decision: Decision, store: EvidenceStore, clause_ids: frozenset[str]) -> Decision:
    if decision.is_system_review:
        return decision.model_copy(update={"validation": CitationReport(valid=True, issues=[])})

    issues: list[EvidenceIssue] = []
    if not decision.conclusions:
        issues.append(EvidenceIssue(code=IssueCode.MISSING_SUPPORT,
                                    message="decision states no conclusion to support"))
    report = validate_decision_citations(
        decision.citations, store, clause_ids, decision.conclusions,
        min_confidence=AUTOMATIC_MIN_CONFIDENCE if decision.route == "automatic" else None)
    issues = issues + report.issues
    if not issues:
        return decision.model_copy(update={"validation": report})

    final = CitationReport(valid=False, issues=issues, error_state=ErrorState.CITATION_INVALID)
    return Decision(
        claim_id=decision.claim_id, decision="undetermined", route="human_review",
        fraud_score=decision.fraud_score, fraud_risk=decision.fraud_risk,
        fraud_risk_basis=decision.fraud_risk_basis, fraud_signals=decision.fraud_signals,
        eligible_amount_eur=None, citations=[], confidence=0.0, needs_human_review=True,
        explanation=("Decision rejetee par le controle des citations ("
                     + "; ".join(f"{i.code.value}: {i.message}" for i in issues[:5])
                     + "). Transmise a un gestionnaire."),
        error_state=ErrorState.CITATION_INVALID,
        review_reasons=["citation_invalid"] + [i.code.value for i in issues],
        rule_path=decision.rule_path + ["Gate: decision rejetee (citations invalides ou non soutenues)"],
        visual_check=decision.visual_check,
        validation=final, rejected=decision.model_dump(mode="json", exclude={"validation", "rejected"}),
    )
