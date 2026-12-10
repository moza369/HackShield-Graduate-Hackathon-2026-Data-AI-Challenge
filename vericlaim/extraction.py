"""Extraction stage: claim file -> validated EvidenceStore (no decision).

Fixed order, decided in code:

    ingest -> attachment check -> form | estimate | image | policy | contract agents
           -> EvidenceStore (fraud / consistency marked ``assessed=False``)

* An agent that crashes never stops the stage: it becomes an
  ``ev-agent-<name>-failed`` evidence with ``error_state=extraction_failed``.
* Every problem evidence carries an ``error_state`` attribute;
  ``ExtractionResult.error_states`` collects them. The decision engine must
  treat any of them as blocking an automatic route.
* The finished store is re-validated through ``parse_store``; if the agents
  produced an invalid store (e.g. colliding ids) the result has no store and
  the structured issues explain why.
"""

from __future__ import annotations

import time
import traceback
from pathlib import Path
from typing import Callable, Optional

from pydantic import BaseModel, ConfigDict, Field

from .agents import contract_agent, estimate_agent, form_agent, image_agent, policy_agent
from .attachments import AttachmentCheck, attachment_evidences, check_attachments
from .errors import ErrorState, EvidenceIssue
from .ingest import Claim, IngestError, load_claim
from .schemas import Consistency, Evidence, EvidenceStore, Fraud, SourceType, parse_store

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POLICIES = ROOT / "data" / "synthetic-dataset" / "policies.json"
DEFAULT_CONTRACT = ROOT / "data" / "synthetic-dataset" / "contracts" / "auto-policy-synthetic.md"


class TraceEvent(BaseModel):
    step: str
    status: str            # ok | failed
    ms: float
    evidences: int = 0
    error: Optional[str] = None


class ExtractionResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    claim: Optional[Claim] = None
    store: Optional[EvidenceStore] = None
    clause_ids: set[str] = Field(default_factory=set)
    attachment_checks: list[AttachmentCheck] = Field(default_factory=list)
    trace: list[TraceEvent] = Field(default_factory=list)
    issues: list[EvidenceIssue] = Field(default_factory=list)   # store validation issues
    fatal_error: Optional[str] = None                            # ingestion failure
    fatal_state: Optional[ErrorState] = None

    @property
    def error_states(self) -> set[ErrorState]:
        states: set[ErrorState] = set()
        if self.fatal_state:
            states.add(self.fatal_state)
        if self.store is None and self.fatal_state is None:
            states.add(ErrorState.EXTRACTION_FAILED)
        for e in (self.store.evidences if self.store else []):
            if "error_state" in e.attributes:
                states.add(ErrorState(e.attributes["error_state"]))
        return states

    @property
    def clean(self) -> bool:
        """True only when a store exists and no evidence reports an error state."""
        return self.store is not None and not self.error_states


def _run(trace: list[TraceEvent], step: str, fn: Callable[[], list[Evidence]]) -> list[Evidence]:
    t0 = time.perf_counter()
    try:
        out = fn()
        trace.append(TraceEvent(step=step, status="ok", ms=round((time.perf_counter() - t0) * 1000, 2),
                                evidences=len(out)))
        return out
    except Exception as exc:  # noqa: BLE001 - isolate the agent, keep the chain going
        err = f"{type(exc).__name__}: {exc}"
        trace.append(TraceEvent(step=step, status="failed", ms=round((time.perf_counter() - t0) * 1000, 2),
                                error=err))
        return [Evidence(
            evidence_id=f"ev-agent-{step.replace('_', '-')}-failed", source_type=SourceType.FORM,
            source_ref=f"agent:{step}", confidence=1.0,
            claim=f"L'agent {step} a echoue ({type(exc).__name__}) : ses conclusions sont absentes.",
            attributes={"agent": step, "extraction_status": "agent_failed", "error": err[:300],
                        "traceback_tail": traceback.format_exc().splitlines()[-1][:300],
                        "error_state": ErrorState.EXTRACTION_FAILED.value},
        )]


def _ai_extractor(llm, llm_provider):
    """``(mode, extractor)`` when the optional LLM assistance is on, else None.
    A provider that cannot even be built (e.g. non-local host) leaves AI off."""
    if llm is None or not llm.enabled:
        return None
    from .llm.estimate_extractor import LLMEstimateExtractor
    from .llm.provider import OllamaProvider, ProviderError
    try:
        provider = llm_provider or OllamaProvider(llm)
    except ProviderError:
        return None
    return (llm.mode, LLMEstimateExtractor(llm, provider))


def extract_claim(claim: Claim, *, policies_path: Path = DEFAULT_POLICIES,
                  contract_path: Path = DEFAULT_CONTRACT,
                  allowed_root: Optional[Path] = None, llm=None, llm_provider=None,
                  ocr=None, ocr_engine=None) -> ExtractionResult:
    """``llm``: optional ``LLMConfig`` (off by default). ``llm_provider``: inject a
    provider (tests); defaults to the local Ollama provider.
    ``ocr``: optional ``OCRConfig`` (off by default). ``ocr_engine``: inject an
    engine (tests); defaults to Tesseract."""
    trace: list[TraceEvent] = []
    result = ExtractionResult(claim=claim, trace=trace)
    ai = _ai_extractor(llm, llm_provider)
    ocr_runner = None
    if ocr is not None and ocr.enabled:
        from .ocr import OCREngine
        ocr_runner = ocr_engine or OCREngine(ocr)

    checks: list[AttachmentCheck] = []

    def attach() -> list[Evidence]:
        checks.extend(check_attachments(claim, allowed_root))
        return attachment_evidences(claim, checks)

    contract = contract_agent.ContractResult()

    def contract_step() -> list[Evidence]:
        nonlocal contract
        contract = contract_agent.parse(contract_path)
        return contract.evidences

    evidences: list[Evidence] = []
    evidences += _run(trace, "form_agent", lambda: form_agent.run(claim))
    evidences += _run(trace, "attachments", attach)
    evidences += _run(trace, "estimate_agent",
                      lambda: estimate_agent.run(claim, checks, ai, ocr_runner) if (ai or ocr_runner)
                      else estimate_agent.run(claim, checks))
    evidences += _run(trace, "image_agent", lambda: image_agent.run(claim, checks))
    evidences += _run(trace, "policy_agent", lambda: policy_agent.run(claim, Path(policies_path)))
    evidences += _run(trace, "contract_agent", contract_step)
    result.attachment_checks = checks
    result.clause_ids = set(contract.clause_ids)
    result.trace = trace          # pydantic copied the list at construction: re-attach the filled one

    candidate = EvidenceStore.model_construct(
        claim_id=claim.claim_id, domain="auto", evidences=evidences,
        fraud=Fraud.not_assessed(), consistency=Consistency.not_assessed())
    store, issues = parse_store(candidate.model_dump(mode="json"))
    result.store, result.issues = store, issues
    return result


def extract_from_file(claim_path: str | Path, claim_id: Optional[str] = None, **kwargs) -> ExtractionResult:
    """Ingest + extract. An ingestion failure is returned, not raised."""
    try:
        claim = load_claim(claim_path, claim_id)
    except IngestError as e:
        return ExtractionResult(fatal_error=str(e), fatal_state=e.error_state)
    return extract_claim(claim, **kwargs)
