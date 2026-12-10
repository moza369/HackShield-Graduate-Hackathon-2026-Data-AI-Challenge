"""Command-line interface.

    python -m vericlaim process <claim.json | kit directory> [--claim-id ID] [--out DIR] [--json] [--explain]
    python -m vericlaim results  [--out results]     # 4 official cases + demo claim -> results/
    python -m vericlaim evaluate [--out results]     # official metrics, perturbations, gates -> results/metrics.json

A kit directory holds either ``claim.json`` (sample format) or ``claims.json``
(synthetic format, then ``--claim-id`` picks the claim). A ``policies.json``
and a single ``contracts/*.md`` next to the claim file are used when present;
otherwise the kit's synthetic policy registry and contract are used.

Exit codes of ``process``:

    0   automatic decision (covered or not covered)
    10  routed to a human (human or fraud review, low-quality piece)
    20  invalid input (missing / malformed claim, missing piece, unknown policy ...)
    30  processing failure (extraction failed, decision rejected by the citation gate, crash)
    2   usage error (bad arguments)

Normal output never prints document contents (estimate lines, descriptions):
only identifiers, codes and reasons. ``--explain`` adds the decision's
explanation text.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from .errors import ErrorState
from .extraction import DEFAULT_CONTRACT, DEFAULT_POLICIES

EXIT_AUTOMATIC, EXIT_REVIEW, EXIT_INVALID_INPUT, EXIT_FAILURE, EXIT_USAGE = 0, 10, 20, 30, 2


def exit_code_for(decision) -> int:
    state = decision.error_state
    if decision.route == "automatic":
        return EXIT_AUTOMATIC
    if state is ErrorState.INVALID_INPUT:
        return EXIT_INVALID_INPUT
    if state in (ErrorState.EXTRACTION_FAILED, ErrorState.CITATION_INVALID):
        return EXIT_FAILURE
    return EXIT_REVIEW


def resolve_source(path: Path) -> tuple[Path, Path, Path]:
    """(claim file, policies file, contract file) for a file or a kit directory."""
    if path.is_dir():
        for name in ("claim.json", "claims.json"):
            if (path / name).is_file():
                claim_file = path / name
                break
        else:
            raise FileNotFoundError(f"{path} contains neither claim.json nor claims.json")
    else:
        claim_file = path
    folder = claim_file.parent
    policies = folder / "policies.json" if (folder / "policies.json").is_file() else DEFAULT_POLICIES
    contracts = sorted((folder / "contracts").glob("*.md")) if (folder / "contracts").is_dir() else []
    contract = contracts[0] if len(contracts) == 1 else DEFAULT_CONTRACT
    return claim_file, policies, contract


def render(result, explain: bool = False) -> str:
    from .results import summary_row

    row = summary_row(result)
    d = result.decision
    lines = [
        f"Claim            : {row['claim_id']}",
        f"Extraction       : {row['extraction']}"
        + (f" ({', '.join(row['extraction_error_states'])})" if row["extraction_error_states"] else ""),
        f"Coverage         : {d.decision}",
        f"Route            : {d.route}" + (f"  [error_state={row['error_state']}]" if row["error_state"] else ""),
        f"Fraud risk       : {d.fraud_risk}"
        + (f" (score {d.fraud_score:.2f})" if d.fraud_score is not None else " (not assessed)")
        + (f"  basis: {d.fraud_risk_basis}" if d.fraud_risk_basis else ""),
        f"Eligible amount  : " + (f"{d.eligible_amount_eur:g} EUR" if d.eligible_amount_eur is not None else "-"),
        f"Reasons          : {', '.join(d.review_reasons) or '-'}",
        f"Evidence cited   : {', '.join(row['evidence_cited']) or '-'}",
        f"Clauses cited    : {', '.join(row['clauses_cited']) or '-'}",
        f"Citation check   : {_gate_text(result)}",
        *_ai_lines(result),
        "Rule path        :",
        *[f"  - {step}" for step in d.rule_path],
    ]
    if explain:
        lines += ["Explanation      :", f"  {d.explanation}"]
    return "\n".join(lines)


def _ai_lines(result) -> list[str]:
    """One line per document on which the optional LLM ran (counts only, no document text)."""
    if result.store is None:
        return []
    lines = []
    for e in result.store.evidences:
        a = e.attributes
        if a.get("extraction_method") == "llm":
            model = a.get("llm_model") or "model unknown"
            if a.get("llm_status") == "ok":
                lines.append(f"AI extraction    : {a.get('document')} via {model} - "
                             f"{len(a.get('ai_fields_verified', []))} field(s) verified, "
                             f"{len(a.get('ai_fields_rejected', {}))} rejected")
            else:
                lines.append(f"AI extraction    : {a.get('document')} not performed ({a.get('llm_status')})")
        if a.get("extraction_method") == "tesseract_ocr" and "ocr_status" in a:
            missing = f", missing language(s): {', '.join(a['ocr_languages_missing'])}" if a.get("ocr_languages_missing") else ""
            lines.append(f"OCR              : {a.get('document')} - {a['ocr_status']}"
                         + (f", mean confidence {a['ocr_mean_confidence']}" if a.get("ocr_mean_confidence") is not None else "")
                         + missing)
    return lines


def _gate_text(result) -> str:
    d = result.decision
    if d.validation is None:
        return "not applicable (processing stopped before a decision)"
    if d.rejected is not None:
        return "FAILED - decision rejected and routed to a human"
    return "passed"


def cmd_process(args) -> int:
    from .pipeline import process
    from .results import summary_row, write_case

    try:
        claim_file, policies, contract = resolve_source(Path(args.source))
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_INVALID_INPUT
    from .llm.provider import LLMConfig
    import os
    from .ocr import OCRConfig
    llm = LLMConfig.from_env(mode=args.llm, model=args.llm_model, timeout_s=args.llm_timeout)
    ocr = OCRConfig(enabled=args.ocr or os.environ.get("VERICLAIM_OCR") == "1")
    try:
        result = process(claim_file, args.claim_id, policies_path=policies, contract_path=contract, llm=llm, ocr=ocr)
    except Exception as e:  # noqa: BLE001 - last-resort guard: never a traceback as the only output
        print(f"error: processing failed ({type(e).__name__}: {e})", file=sys.stderr)
        return EXIT_FAILURE
    if args.out:
        write_case(result, Path(args.out))
    if args.json:
        print(json.dumps(summary_row(result), indent=2, ensure_ascii=False))
    else:
        print(render(result, explain=args.explain))
    return exit_code_for(result.decision)


def cmd_results(args) -> int:
    from .results import generate

    rows = generate(Path(args.out))
    for r in rows:
        print(f"{r['claim_id']:14} {r['decision']:13} {r['route']:13} risk={r['fraud_risk']:8} "
              f"clauses={','.join(r['clauses_cited']) or '-'}")
    print(f"wrote {len(rows)} claim folders, summary.json and example-decision.json to {args.out}")
    return 0


def cmd_evaluate(args) -> int:
    from .evaluate import run

    report = run(Path(args.out))
    m = report["official"]["metrics"]
    lat = report["runtime"]["latency_ms"]
    print(f"official-dev  n={m['n']}  decision={m['decision_accuracy']}  route={m['route_accuracy']}  "
          f"fraud_risk={m['fraud_risk_accuracy']}  required_citations={m['required_citations_rate']}  "
          f"citations_existing={m['citations_existing']}  schema_errors={m['schema_errors']}")
    print(f"latency ms    mean={lat['mean']}  p95={lat['p95']}  ({lat['runs']} runs)")
    print(f"perturbations {report['perturbations']['passed']}/{report['perturbations']['n']} behaved as expected")
    for p in report["perturbations"]["cases"]:
        print(f"  {'ok ' if p['passed'] else 'FAIL'} {p['name']:28} -> {p['observed']['decision']}/{p['observed']['route']}"
              + (f" [{p['observed']['error_state']}]" if p["observed"]["error_state"] else ""))
    print(f"gates         {report['gates']['passed']}/{report['gates']['n']} passed")
    for g in report["gates"]["checks"]:
        print(f"  {'ok ' if g['passed'] else 'FAIL'} {g['name']}")
    for dev in report["official"]["deviations"]:
        print(f"  deviation {dev['claim_id']} {dev['field']}: expected {dev['expected']}, got {dev['actual']}")
    print(f"wrote {Path(args.out) / 'metrics.json'} (deterministic) and {Path(args.out) / 'runtime-report.json'} (timings)")
    all_ok = (report["perturbations"]["passed"] == report["perturbations"]["n"]
              and report["gates"]["passed"] == report["gates"]["n"])
    return 0 if all_ok else EXIT_FAILURE


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m vericlaim", description="VeriClaim - traceable claim triage")
    sub = p.add_subparsers(dest="command", required=True)

    pr = sub.add_parser("process", help="process one claim (claim file or kit directory)")
    pr.add_argument("source", help="claim.json / claims.json, or a directory containing one")
    pr.add_argument("--claim-id", help="claim to process when the file holds several")
    pr.add_argument("--out", help="also write evidence-store.json, decision.json, stages.json under this folder")
    pr.add_argument("--json", action="store_true", help="print the machine-readable summary")
    pr.add_argument("--explain", action="store_true", help="also print the decision explanation text")
    pr.add_argument("--llm", choices=["off", "fallback", "crosscheck"], default=None,
                    help="optional local-LLM assistance for estimates (default: off, or $VERICLAIM_LLM_MODE)")
    pr.add_argument("--llm-model", default=None, help="Ollama model (default: qwen3.5:4b or $VERICLAIM_LLM_MODEL)")
    pr.add_argument("--llm-timeout", type=float, default=None, help="seconds per LLM call (default: 90)")
    pr.add_argument("--ocr", action="store_true",
                    help="OCR PDFs that have no usable text layer with local Tesseract (default: off, or $VERICLAIM_OCR=1)")
    pr.set_defaults(func=cmd_process)

    rs = sub.add_parser("results", help="generate results/ for the official cases and the demo claim")
    rs.add_argument("--out", default="results")
    rs.set_defaults(func=cmd_results)

    ev = sub.add_parser("evaluate", help="measure official cases, perturbations and safety gates")
    ev.add_argument("--out", default="results")
    ev.set_defaults(func=cmd_evaluate)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
