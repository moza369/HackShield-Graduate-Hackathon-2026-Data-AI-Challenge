"""Deterministic pipeline: claim file -> extraction -> audit -> fraud -> blind arbiter.

The order is fixed in code. Each stage hands the next one a validated
EvidenceStore; the arbiter receives only the blind view of the assessed store
and the clause ids verified in the contract.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from . import arbiter, consistency, fraud
from .blind import blind_view
from .decision import Decision
from .errors import ErrorState
from .extraction import ExtractionResult, TraceEvent, extract_from_file
from .schemas import EvidenceStore, parse_store


class PipelineResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    extraction: ExtractionResult
    store: Optional[EvidenceStore] = None          # assessed, blind store the arbiter saw
    decision: Decision
    trace: list[TraceEvent] = Field(default_factory=list)


def _stage(trace: list[TraceEvent], step: str, fn):
    t0 = time.perf_counter()
    try:
        out = fn()
        trace.append(TraceEvent(step=step, status="ok", ms=round((time.perf_counter() - t0) * 1000, 2)))
        return out, None
    except Exception as exc:  # noqa: BLE001 - recorded; the claim goes to a human
        err = f"{type(exc).__name__}: {exc}"
        trace.append(TraceEvent(step=step, status="failed", ms=round((time.perf_counter() - t0) * 1000, 2), error=err))
        return None, err


def _failed(claim_id: str, state: ErrorState, why: str, path: list[str]) -> Decision:
    return Decision(claim_id=claim_id, decision="undetermined", route="human_review", fraud_score=None,
                    fraud_risk="unknown", citations=[], confidence=0.0, needs_human_review=True,
                    explanation=f"Traitement interrompu : {why}. Dossier transmis a un gestionnaire.",
                    error_state=state, review_reasons=[state.value], rule_path=path)


def assess(store: EvidenceStore) -> EvidenceStore:
    """Run the consistency auditor then the fraud aggregator; revalidate."""
    audited = store.model_copy(update={"consistency": consistency.audit(store)})
    assessed = audited.model_copy(update={"fraud": fraud.aggregate(audited)})
    checked, issues = parse_store(assessed.model_dump(mode="json"))
    if checked is None:
        raise ValueError("assessed store failed validation: " + "; ".join(i.message for i in issues))
    return checked


def process(claim_path: str | Path, claim_id: Optional[str] = None, **extract_kwargs) -> PipelineResult:
    ext = extract_from_file(claim_path, claim_id, **extract_kwargs)
    trace = list(ext.trace)
    cid = ext.claim.claim_id if ext.claim else (claim_id or "unknown")

    if ext.store is None:
        state = ext.fatal_state or ErrorState.EXTRACTION_FAILED
        why = ext.fatal_error or "EvidenceStore invalide (" + "; ".join(i.message for i in ext.issues) + ")"
        return PipelineResult(extraction=ext, decision=_failed(cid, state, why, ["Extraction : echec"]), trace=trace)

    assessed, err = _stage(trace, "assessment", lambda: assess(ext.store))
    if assessed is None:
        return PipelineResult(extraction=ext, decision=_failed(cid, ErrorState.EXTRACTION_FAILED, err,
                                                               ["Audit / fraude : echec"]), trace=trace)
    blind, err = _stage(trace, "blind_view", lambda: blind_view(assessed))
    if blind is None:
        return PipelineResult(extraction=ext, decision=_failed(cid, ErrorState.EXTRACTION_FAILED, err,
                                                               ["Vue aveugle : echec"]), trace=trace)
    decision, err = _stage(trace, "arbiter", lambda: arbiter.decide(blind, frozenset(ext.clause_ids)))
    if decision is None:
        decision = _failed(cid, ErrorState.NEEDS_HUMAN_REVIEW, err, ["Arbitre : echec"])
    return PipelineResult(extraction=ext, store=blind, decision=decision, trace=trace)
