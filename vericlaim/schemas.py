"""Pydantic models for the VeriClaim EvidenceStore.

They mirror ``contracts/evidence-store.schema.json`` field for field, so
``store.model_dump(mode="json")`` always validates against the official
contract. On top of the contract they enforce invariants a JSON Schema cannot
express:

* evidence ids are unique inside a store;
* evidence ``claim`` text is not blank;
* confidence is a finite number in [0, 1] (NaN / inf rejected);
* every evidence id referenced by a fraud or consistency detail exists.

Optional ``details`` lists on ``fraud`` and ``consistency`` carry structured,
citable signals; the contract allows these extra properties.

Use ``parse_store`` to turn untrusted data into either a store or a list of
structured ``EvidenceIssue`` objects (never a bare exception).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from .errors import EvidenceIssue, EvidenceStoreError, IssueCode

EVIDENCE_ID_PATTERN = r"^ev-[a-z0-9-]+$"
EVIDENCE_ID_RE = re.compile(EVIDENCE_ID_PATTERN)
CLAUSE_ID_RE = re.compile(r"^C-\d{2,}$")


class SourceType(str, Enum):
    FORM = "form"
    IMAGE = "image"
    PDF = "pdf"
    AUDIO = "audio"
    CONTRACT = "contract"


class ConsistencyStatus(str, Enum):
    CONSISTENT = "consistent"
    AMBIGUOUS = "ambiguous"
    INCONSISTENT = "inconsistent"


class Evidence(BaseModel):
    """One structured finding written by a specialist."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: str = Field(pattern=EVIDENCE_ID_PATTERN)
    source_type: SourceType
    source_ref: Optional[str] = None
    claim: str
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    attributes: dict[str, Any] = Field(default_factory=dict)

    @field_validator("claim")
    @classmethod
    def _claim_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise PydanticCustomError("empty_claim_text", "evidence claim text is blank")
        return v


class Signal(BaseModel):
    """A structured fraud or consistency signal and the evidence behind it."""

    model_config = ConfigDict(extra="forbid")

    name: str
    explanation: str
    evidence_ids: list[str] = Field(min_length=1)
    weight: Optional[float] = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    strength: Optional[Literal["strong", "weak"]] = None
    # "inconsistency": pieces disagree (reported, never weighted as fraud);
    # "suspicious_indicator": a known fraud pattern about the claimed damage (weighted)
    category: Optional[Literal["inconsistency", "suspicious_indicator"]] = None


class Fraud(BaseModel):
    """``assessed=False`` marks a placeholder written before the fraud stage
    ran (the contract requires a score). A decision must never rely on it."""

    model_config = ConfigDict(extra="forbid")

    score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    signals: list[str]
    details: list[Signal] = Field(default_factory=list)
    assessed: bool = True
    checks_run: list[str] = Field(default_factory=list)
    checks_skipped: list[str] = Field(default_factory=list)   # a check whose inputs were missing

    @classmethod
    def not_assessed(cls) -> "Fraud":
        return cls(score=0.0, signals=["Risque de fraude non evalue (etape d'extraction)."], assessed=False)


class Consistency(BaseModel):
    """``assessed=False``: the consistency auditor has not run yet."""

    model_config = ConfigDict(extra="forbid")

    status: ConsistencyStatus
    issues: list[str]
    details: list[Signal] = Field(default_factory=list)
    assessed: bool = True

    @classmethod
    def not_assessed(cls) -> "Consistency":
        return cls(status=ConsistencyStatus.AMBIGUOUS,
                   issues=["Coherence non auditee (etape d'extraction)."], assessed=False)


class EvidenceStore(BaseModel):
    """The only interface between specialists and the arbiter."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(min_length=1)
    domain: str = Field(pattern=r"^auto$")
    evidences: list[Evidence]
    fraud: Fraud
    consistency: Consistency

    @model_validator(mode="after")
    def _store_invariants(self) -> "EvidenceStore":
        counts = Counter(e.evidence_id for e in self.evidences)
        dupes = sorted(i for i, n in counts.items() if n > 1)
        if dupes:
            raise PydanticCustomError(
                "duplicate_evidence_id",
                "duplicate evidence ids: {ids}",
                {"ids": dupes},
            )
        known = set(counts)
        dangling = sorted(
            {i for s in self.fraud.details + self.consistency.details for i in s.evidence_ids}
            - known
        )
        if dangling:
            raise PydanticCustomError(
                "unknown_signal_evidence",
                "signal details cite unknown evidence ids: {ids}",
                {"ids": dangling},
            )
        return self

    # -- read helpers (used downstream by the arbiter) ---------------------
    def ids(self) -> set[str]:
        return {e.evidence_id for e in self.evidences}

    def get(self, evidence_id: str) -> Optional[Evidence]:
        return next((e for e in self.evidences if e.evidence_id == evidence_id), None)

    def by_source(self, source_type: SourceType | str) -> list[Evidence]:
        st = SourceType(source_type)
        return [e for e in self.evidences if e.source_type == st]


# ---------------------------------------------------------------------------
# Untrusted data -> store or structured issues
# ---------------------------------------------------------------------------

def _raw_evidence_id(data: Any, index: Any) -> Optional[str]:
    try:
        value = data["evidences"][index]["evidence_id"]
    except (KeyError, IndexError, TypeError):
        return None
    return value if isinstance(value, str) else None


def _issue_from_error(err: dict, data: Any) -> list[EvidenceIssue]:
    loc = tuple(err.get("loc", ()))
    etype = err.get("type", "")
    msg = err.get("msg", "")
    ctx = err.get("ctx") or {}

    if etype == "duplicate_evidence_id":
        return [
            EvidenceIssue(code=IssueCode.DUPLICATE_EVIDENCE_ID, evidence_id=i,
                          message=f"evidence id '{i}' appears more than once")
            for i in ctx.get("ids", [])
        ]
    if etype == "unknown_signal_evidence":
        return [
            EvidenceIssue(code=IssueCode.UNKNOWN_SIGNAL_EVIDENCE, evidence_id=i,
                          message=f"a fraud/consistency signal cites '{i}', which is not in the store")
            for i in ctx.get("ids", [])
        ]

    if len(loc) >= 2 and loc[0] == "evidences" and isinstance(loc[1], int):
        field = str(loc[2]) if len(loc) > 2 else None
        ev_id = _raw_evidence_id(data, loc[1])
        where = f"evidences[{loc[1]}]" + (f".{field}" if field else "")
        if field == "evidence_id":
            code = IssueCode.INVALID_EVIDENCE_ID
        elif field == "source_type":
            code = IssueCode.INVALID_SOURCE_TYPE
        elif field == "confidence" and etype in (
            "greater_than_equal", "less_than_equal", "finite_number"
        ):
            code = IssueCode.CONFIDENCE_OUT_OF_RANGE
        elif field == "claim" and etype == "empty_claim_text":
            code = IssueCode.EMPTY_CLAIM_TEXT
        else:
            code = IssueCode.INVALID_EVIDENCE
        return [EvidenceIssue(code=code, evidence_id=ev_id, field=where, message=msg)]

    where = ".".join(str(p) for p in loc) or None
    return [EvidenceIssue(code=IssueCode.INVALID_STORE, field=where, message=msg)]


def parse_store(data: Any) -> tuple[Optional[EvidenceStore], list[EvidenceIssue]]:
    """Validate untrusted data. Returns ``(store, [])`` or ``(None, issues)``."""
    try:
        return EvidenceStore.model_validate(data), []
    except ValidationError as exc:
        issues: list[EvidenceIssue] = []
        for err in exc.errors(include_url=False):
            issues.extend(_issue_from_error(err, data))
        # The model-level duplicate check only runs once every field is valid;
        # scan the raw ids too so duplicates are reported alongside field errors.
        reported = {i.evidence_id for i in issues if i.code == IssueCode.DUPLICATE_EVIDENCE_ID}
        for dup in _raw_duplicate_ids(data):
            if dup not in reported:
                issues.append(EvidenceIssue(code=IssueCode.DUPLICATE_EVIDENCE_ID, evidence_id=dup,
                                            message=f"evidence id '{dup}' appears more than once"))
        return None, issues


def _raw_duplicate_ids(data: Any) -> list[str]:
    try:
        raw = [e.get("evidence_id") for e in data["evidences"] if isinstance(e, dict)]
    except (KeyError, TypeError):
        return []
    counts = Counter(i for i in raw if isinstance(i, str))
    return sorted(i for i, n in counts.items() if n > 1)


def parse_store_or_raise(data: Any) -> EvidenceStore:
    store, issues = parse_store(data)
    if store is None:
        raise EvidenceStoreError(issues)
    return store


def is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
