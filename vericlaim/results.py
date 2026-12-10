"""Write per-claim outputs and the machine-readable summary.

Layout (``results/``):

    <claim_id>/evidence-store.json   assessed, blind EvidenceStore the arbiter saw
    <claim_id>/decision.json         final decision (after the citation gate)
    <claim_id>/stages.json           stage-by-stage status (no timings)
    summary.json                     one row per processed claim
    example-decision.json            RESULTS_EXPECTATIONS.md format, for the covered case

Every file written here is deterministic: re-running on the same inputs
produces byte-identical files. Runtime measurements (latency, library versions)
are kept out of these artifacts and written by ``vericlaim.evaluate`` to
``runtime-report.json`` only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from .decision import Decision
from .pipeline import PipelineResult, process

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_CLAIMS = ROOT / "data" / "synthetic-dataset" / "claims.json"
SAMPLE_CLAIM = ROOT / "data" / "sample-claim" / "claim.json"

# fields required by RESULTS_EXPECTATIONS.md, in its order, plus the risk band and error state
EXAMPLE_FIELDS = ["claim_id", "decision", "route", "fraud_score", "fraud_risk", "fraud_signals",
                  "eligible_amount_eur", "citations", "confidence", "needs_human_review", "error_state", "explanation"]


def dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=False) + "\n", encoding="utf-8")


def clause_citations(decision: Decision) -> list[str]:
    return [c for c in decision.citations if c.startswith("C-")]


def evidence_citations(decision: Decision) -> list[str]:
    return [c for c in decision.citations if c.startswith("ev-")]


def summary_row(result: PipelineResult) -> dict[str, Any]:
    d = result.decision
    ext = result.extraction
    return {
        "claim_id": d.claim_id,
        "extraction": "clean" if ext.clean else "problems",
        "extraction_error_states": sorted(s.value for s in ext.error_states),
        "decision": d.decision,
        "route": d.route,
        "needs_human_review": d.needs_human_review,
        "error_state": d.error_state.value if d.error_state else None,
        "fraud_score": d.fraud_score,
        "fraud_risk": d.fraud_risk,
        "eligible_amount_eur": d.eligible_amount_eur,
        "review_reasons": d.review_reasons,
        "evidence_cited": evidence_citations(d),
        "clauses_cited": clause_citations(d),
        "citations_valid": None if d.validation is None else d.validation.valid,
        "rule_path": d.rule_path,
    }


def write_case(result: PipelineResult, out_root: Path) -> dict[str, Any]:
    out = Path(out_root) / result.decision.claim_id
    if result.store is not None:
        dump(result.store.model_dump(mode="json"), out / "evidence-store.json")
    dump(result.decision.model_dump(mode="json"), out / "decision.json")
    dump({"claim_id": result.decision.claim_id,
          "stages": [{"step": t.step, "status": t.status, "evidences": t.evidences, "error": t.error}
                     for t in result.trace]}, out / "stages.json")
    return summary_row(result)


def example_decision(decision: Decision) -> dict[str, Any]:
    full = decision.model_dump(mode="json")
    return {k: full[k] for k in EXAMPLE_FIELDS}


def official_inputs() -> list[tuple[Path, Optional[str]]]:
    claims = json.loads(SYNTHETIC_CLAIMS.read_text(encoding="utf-8"))
    return [(SYNTHETIC_CLAIMS, c["claim_id"]) for c in claims] + [(SAMPLE_CLAIM, None)]


def generate(out_root: Path) -> list[dict[str, Any]]:
    """Process the 4 official cases and the demo claim; write every output."""
    rows, covered = [], None
    for path, cid in official_inputs():
        result = process(path, cid)
        rows.append(write_case(result, out_root))
        if covered is None and result.decision.decision == "covered":
            covered = result.decision
    dump({"generated_by": "python -m vericlaim results", "claims": rows}, Path(out_root) / "summary.json")
    if covered is not None:
        dump(example_decision(covered), Path(out_root) / "example-decision.json")
    return rows
