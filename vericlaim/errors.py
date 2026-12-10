"""Structured errors for the evidence layer.

Two vocabularies live here:

* ``ErrorState``: the five minimal pipeline states required by ARCHITECTURE.md.
  A claim that cannot be decided automatically always ends in one of them.
* ``IssueCode`` + ``EvidenceIssue``: fine-grained, machine-readable reasons
  attached to a rejected store or a rejected decision. They are data, never
  exceptions, so a rejected output stays observable (README: "Une sortie
  invalide doit etre rejetee explicitement et rester observable").
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict


class ErrorState(str, Enum):
    """Minimal error states named in ARCHITECTURE.md."""

    INVALID_INPUT = "invalid_input"
    LOW_QUALITY = "low_quality"
    EXTRACTION_FAILED = "extraction_failed"
    CITATION_INVALID = "citation_invalid"
    NEEDS_HUMAN_REVIEW = "needs_human_review"


class IssueCode(str, Enum):
    # --- evidence / store structure -------------------------------------
    INVALID_EVIDENCE = "invalid_evidence"            # field-level schema failure
    INVALID_EVIDENCE_ID = "invalid_evidence_id"      # not ^ev-[a-z0-9-]+$
    DUPLICATE_EVIDENCE_ID = "duplicate_evidence_id"
    INVALID_SOURCE_TYPE = "invalid_source_type"
    CONFIDENCE_OUT_OF_RANGE = "confidence_out_of_range"
    EMPTY_CLAIM_TEXT = "empty_claim_text"
    INVALID_STORE = "invalid_store"                  # any other store-level failure
    UNKNOWN_SIGNAL_EVIDENCE = "unknown_signal_evidence"  # fraud/consistency detail cites a missing id

    # --- citations -------------------------------------------------------
    EMPTY_CITATIONS = "empty_citations"
    NO_EVIDENCE_CITATION = "no_evidence_citation"    # only clause ids cited
    UNKNOWN_EVIDENCE = "unknown_evidence"            # fabricated / missing evidence id
    UNKNOWN_CLAUSE = "unknown_clause"                # clause id not in the contract
    MALFORMED_CITATION = "malformed_citation"        # neither ev-... nor C-NN
    DUPLICATE_CITATION = "duplicate_citation"
    CITATION_NOT_PUBLISHED = "citation_not_published"  # used by a conclusion, absent from decision.citations

    # --- citation support ------------------------------------------------
    UNKNOWN_CONCLUSION_KIND = "unknown_conclusion_kind"
    MISSING_SUPPORT = "missing_support"              # no cited evidence carries a required attribute
    VALUE_MISMATCH = "value_mismatch"                # stated value not found in cited evidence
    LOW_CONFIDENCE_SUPPORT = "low_confidence_support"
    MISSING_CLAUSE_SUPPORT = "missing_clause_support"  # conclusion requires a clause citation


class EvidenceIssue(BaseModel):
    """One machine-readable problem. ``evidence_id``/``field`` locate it."""

    model_config = ConfigDict(frozen=True)

    code: IssueCode
    message: str
    evidence_id: Optional[str] = None
    field: Optional[str] = None


class EvidenceStoreError(ValueError):
    """Raised by ``parse_store_or_raise``; carries the structured issues."""

    def __init__(self, issues: list[EvidenceIssue]):
        self.issues = issues
        super().__init__("; ".join(f"{i.code.value}: {i.message}" for i in issues))
