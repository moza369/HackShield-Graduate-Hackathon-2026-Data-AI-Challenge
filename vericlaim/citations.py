"""Citation validation: existence and support.

Two independent checks, both returning structured ``EvidenceIssue`` lists:

1. **Existence** (``check_citations``): every cited id is either an evidence id
   present in the store, or a clause id present in the contract. The clause set
   must be passed explicitly; there is no "skip clause checks" mode. A decision
   must cite at least one evidence id.

2. **Support** (``check_support``): a cited evidence must actually back the
   conclusion it is cited for. Each conclusion *kind* declares which evidence
   attributes it needs (``SUPPORT_RULES``), and a conclusion may state the values
   it relies on (``expected``), which must appear verbatim in a cited evidence.
   This is what turns EVALUATOR_GUIDE step 3 ("the evidence text supports the
   conclusion") into an automated test.

Attribute vocabulary used by the rules (extractors must write these keys):

    incident_date, incident_type, amount_eur, deductible_eur, coverage,
    effective_from, effective_to, document_date, attachment_status,
    damage_present, severity, zone, zone_tags, visual_status

Image evidence in this version never carries ``damage_present`` / ``severity``
(no validated damage model), so ``image_damage`` cannot currently be supported.

Derived numbers (e.g. eligible = amount - deductible) are not looked up: the
conclusion states its inputs in ``expected`` and the arbiter computes the rest.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from pydantic import BaseModel, Field

from .errors import ErrorState, EvidenceIssue, IssueCode
from .schemas import CLAUSE_ID_RE, EVIDENCE_ID_RE, Evidence, EvidenceStore


@dataclass(frozen=True)
class SupportRule:
    """What a conclusion of a given kind needs from its cited evidence.

    ``groups``: each inner tuple is satisfied when at least one cited evidence
    carries (non-null) at least one of its attribute keys.
    ``min_evidence_with``: attribute -> minimum number of *distinct* cited
    evidences carrying it (a contradiction needs two sides).
    ``clause_required``: the conclusion must also cite a contract clause.
    """

    groups: tuple[tuple[str, ...], ...] = ()
    min_evidence_with: dict[str, int] = field(default_factory=dict)
    clause_required: bool = False


SUPPORT_RULES: dict[str, SupportRule] = {
    # covered + amount: estimate amount and deductible must both be cited
    "eligible_amount": SupportRule(groups=(("amount_eur",), ("deductible_eur",)), clause_required=True),
    # incident inside / outside the policy window
    "coverage_period": SupportRule(
        groups=(("incident_date",), ("effective_from", "effective_to")), clause_required=True
    ),
    "peril_covered": SupportRule(groups=(("incident_type",), ("coverage",)), clause_required=True),
    "peril_excluded": SupportRule(groups=(("incident_type",),), clause_required=True),
    # the policy does not include the coverage the declared peril needs
    "coverage_absent": SupportRule(groups=(("incident_type",), ("coverage",)), clause_required=True),
    # a piece is missing / unreadable / low quality, or a field / record could not be extracted
    "missing_evidence": SupportRule(
        groups=(("attachment_status", "form_status", "policy_status", "extraction_status", "contract_status",
                 "visual_status"),),
        clause_required=True),
    # the repair estimate names repaired parts (the documentary proof of the damage)
    "damage_documented": SupportRule(groups=(("incident_type",), ("zone_tags",))),
    # the dossier holds no repair evidence for the claimed amount
    "incomplete_evidence": SupportRule(groups=(("declared_kinds", "attachment_count"),), clause_required=True),
    # contradictions need both sides cited
    "amount_contradiction": SupportRule(min_evidence_with={"amount_eur": 2}),
    "date_contradiction": SupportRule(groups=(("incident_date",), ("document_date",))),
    "declaration_contradiction": SupportRule(groups=(("incident_date",), ("declared_date",))),
    "declaration_delay": SupportRule(groups=(("incident_date",), ("declared_date",))),
    # routing a dossier to a fraud investigator must name the clause that requires it
    "fraud_review_required": SupportRule(clause_required=True),
    # low confidence or non-conclusive inconsistency: the cited evidence must exist (checked
    # by the existence gate); no specific attribute is required
    "ambiguity_review": SupportRule(),
    # what a photo shows
    "image_damage": SupportRule(groups=(("damage_present", "severity"),)),
}


class Conclusion(BaseModel):
    """One claim made by a decision, with the citations offered for it."""

    kind: str
    citations: list[str]
    expected: dict[str, Any] = Field(default_factory=dict)


class CitationReport(BaseModel):
    valid: bool
    issues: list[EvidenceIssue]
    error_state: Optional[ErrorState] = None


# ---------------------------------------------------------------------------
# Existence
# ---------------------------------------------------------------------------

def check_citations(
    citations: Iterable[str],
    store: EvidenceStore,
    clause_ids: Iterable[str],
    *,
    require_evidence: bool = True,
) -> list[EvidenceIssue]:
    cited = list(citations)
    clauses = set(clause_ids)
    known = store.ids()
    issues: list[EvidenceIssue] = []

    if not cited:
        return [EvidenceIssue(code=IssueCode.EMPTY_CITATIONS, message="decision cites nothing")]

    seen: set[str] = set()
    for cid in cited:
        if cid in seen:
            issues.append(EvidenceIssue(code=IssueCode.DUPLICATE_CITATION, evidence_id=cid,
                                        message=f"'{cid}' is cited more than once"))
            continue
        seen.add(cid)
        if EVIDENCE_ID_RE.match(cid):
            if cid not in known:
                issues.append(EvidenceIssue(code=IssueCode.UNKNOWN_EVIDENCE, evidence_id=cid,
                                            message=f"'{cid}' does not exist in the EvidenceStore"))
        elif CLAUSE_ID_RE.match(cid):
            if cid not in clauses:
                issues.append(EvidenceIssue(code=IssueCode.UNKNOWN_CLAUSE, evidence_id=cid,
                                            message=f"clause '{cid}' does not exist in the contract"))
        else:
            issues.append(EvidenceIssue(code=IssueCode.MALFORMED_CITATION, evidence_id=cid,
                                        message=f"'{cid}' is neither an evidence id nor a clause id"))

    if require_evidence and not any(EVIDENCE_ID_RE.match(c) for c in cited):
        issues.append(EvidenceIssue(code=IssueCode.NO_EVIDENCE_CITATION,
                                    message="decision cites clauses but no evidence"))
    return issues


# ---------------------------------------------------------------------------
# Support
# ---------------------------------------------------------------------------

def _has(e: Evidence, key: str) -> bool:
    return e.attributes.get(key) is not None


def _same_value(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isfinite(a) and math.isfinite(b) and abs(float(a) - float(b)) <= 0.005
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().casefold() == b.strip().casefold()
    return a == b


def check_support(
    conclusion: Conclusion,
    store: EvidenceStore,
    *,
    min_confidence: Optional[float] = None,
) -> list[EvidenceIssue]:
    rule = SUPPORT_RULES.get(conclusion.kind)
    if rule is None:
        return [EvidenceIssue(code=IssueCode.UNKNOWN_CONCLUSION_KIND,
                              message=f"no support rule for conclusion kind '{conclusion.kind}'")]

    # only existing evidence can support anything; unknown ids are an existence issue
    cited = [e for c in dict.fromkeys(conclusion.citations) if (e := store.get(c)) is not None]
    issues: list[EvidenceIssue] = []
    used: dict[str, Evidence] = {}

    for group in rule.groups:
        backers = [e for e in cited if any(_has(e, k) for k in group)]
        if not backers:
            issues.append(EvidenceIssue(
                code=IssueCode.MISSING_SUPPORT, field="|".join(group),
                message=f"'{conclusion.kind}' needs cited evidence with {' or '.join(group)}"))
        used.update({e.evidence_id: e for e in backers})

    for key, n in rule.min_evidence_with.items():
        backers = [e for e in cited if _has(e, key)]
        if len(backers) < n:
            issues.append(EvidenceIssue(
                code=IssueCode.MISSING_SUPPORT, field=key,
                message=f"'{conclusion.kind}' needs {n} distinct cited evidences with {key}, got {len(backers)}"))
        used.update({e.evidence_id: e for e in backers})

    for key, value in conclusion.expected.items():
        matching = [e for e in cited if key in e.attributes and _same_value(e.attributes[key], value)]
        if not matching:
            issues.append(EvidenceIssue(
                code=IssueCode.VALUE_MISMATCH, field=key,
                message=f"no cited evidence states {key} = {value!r}"))
        used.update({e.evidence_id: e for e in matching})

    if rule.clause_required and not any(CLAUSE_ID_RE.match(c) for c in conclusion.citations):
        issues.append(EvidenceIssue(code=IssueCode.MISSING_CLAUSE_SUPPORT,
                                    message=f"'{conclusion.kind}' must cite a contract clause"))

    if min_confidence is not None:
        for e in used.values():
            if e.confidence < min_confidence:
                issues.append(EvidenceIssue(
                    code=IssueCode.LOW_CONFIDENCE_SUPPORT, evidence_id=e.evidence_id,
                    message=f"'{e.evidence_id}' supports '{conclusion.kind}' with confidence "
                            f"{e.confidence:.2f} < {min_confidence:.2f}"))
    return issues


# ---------------------------------------------------------------------------
# One entry point for the decision gate
# ---------------------------------------------------------------------------

def validate_decision_citations(
    citations: Iterable[str],
    store: EvidenceStore,
    clause_ids: Iterable[str],
    conclusions: Iterable[Conclusion] = (),
    *,
    min_confidence: Optional[float] = None,
) -> CitationReport:
    """Existence check on the decision's citation list, plus a support check
    for each conclusion. Every conclusion citation must also appear in the
    decision's own citation list, so the published citations are complete."""
    cited = list(citations)
    clauses = set(clause_ids)
    issues = check_citations(cited, store, clauses)
    for concl in conclusions:
        for cid in concl.citations:
            if cid not in cited:
                issues.append(EvidenceIssue(
                    code=IssueCode.CITATION_NOT_PUBLISHED, evidence_id=cid,
                    message=f"conclusion '{concl.kind}' cites '{cid}', absent from the decision citations"))
        issues.extend(check_support(concl, store, min_confidence=min_confidence))
    valid = not issues
    return CitationReport(valid=valid, issues=issues,
                          error_state=None if valid else ErrorState.CITATION_INVALID)
