"""Reproducible evaluation: official cases, perturbations and safety gates.

Everything reported is measured when this runs; nothing is typed in by hand.

* ``official``: the 4 evaluator cases against ``expected-results.json``.
  These labels were visible during development: this is a development set,
  not a held-out test, and the report says so.
* ``perturbations``: synthetic variants built in a temporary copy of the kit
  (missing file, unreadable file, altered or ambiguous field, ...). Each has a
  generic expected behaviour (route / error state / cited clause), written
  before running and never derived from the output.
* ``gates``: the safety properties the jury checks by hand (not-assessed store,
  fabricated citation, unverified clause, arbiter without raw files).

``metrics.json`` is fully deterministic. Wall-clock latency and library
versions are machine-dependent; they go to ``runtime-report.json`` only.
"""

from __future__ import annotations

import json
import platform
import shutil
import statistics
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path
from typing import Any, Callable

import jsonschema

from . import __version__
from .arbiter import decide
from .decision import finalize
from .extraction import extract_from_file
from .pipeline import process
from .results import ROOT, dump
from .schemas import parse_store_or_raise

DATA = ROOT / "data"
EXPECTED_FILE = DATA / "synthetic-dataset" / "expected-results.json"
SCHEMA_FILE = ROOT / "contracts" / "evidence-store.schema.json"
LATENCY_REPEATS = 5


def _percentile(values: list[float], q: float) -> float:
    s = sorted(values)
    k = max(0, min(len(s) - 1, round(q * (len(s) - 1))))
    return round(s[k], 3)


def _ratio(num: int, den: int):
    return round(num / den, 4) if den else None


# --- official cases ------------------------------------------------------------------------------

def evaluate_official() -> dict[str, Any]:
    expected = json.loads(EXPECTED_FILE.read_text(encoding="utf-8"))
    claims_file = DATA / "synthetic-dataset" / "claims.json"
    validator = jsonschema.Draft202012Validator(json.loads(SCHEMA_FILE.read_text(encoding="utf-8")))

    rows, timings, stage_failures, explanations = [], [], {}, []
    schema_errors = cites_total = cites_existing = 0
    for exp in expected:
        cid = exp["claim_id"]
        runs = []
        for _ in range(LATENCY_REPEATS):
            t0 = time.perf_counter()
            r = process(claims_file, cid)
            runs.append((time.perf_counter() - t0) * 1000)
        timings += runs
        d = r.decision
        explanations.append((cid, d.explanation))
        for t in r.trace:
            if t.status != "ok":
                stage_failures[t.step] = stage_failures.get(t.step, 0) + 1
        errors = list(validator.iter_errors(r.store.model_dump(mode="json"))) if r.store else ["no store"]
        schema_errors += len(errors)
        known = (r.store.ids() if r.store else set()) | set(r.extraction.clause_ids)
        cites_total += len(d.citations)
        cites_existing += sum(1 for c in d.citations if c in known)
        rows.append({
            "claim_id": cid,
            "expected": {k: exp[k] for k in ("coverage_decision", "route", "fraud_risk", "required_citations")},
            "actual": {"decision": d.decision, "route": d.route, "fraud_risk": d.fraud_risk,
                       "fraud_score": d.fraud_score, "eligible_amount_eur": d.eligible_amount_eur,
                       "citations": d.citations, "error_state": d.error_state.value if d.error_state else None},
            "decision_match": d.decision == exp["coverage_decision"],
            "route_match": d.route == exp["route"],
            "fraud_risk_match": d.fraud_risk == exp["fraud_risk"],
            "required_citations_present": set(exp["required_citations"]) <= set(d.citations),
            "citation_gate_passed": bool(d.validation and d.validation.valid),
            "schema_errors": len(errors),
        })

    n = len(rows)
    # fraud flag = "high" risk; positives as labelled in expected-results.json
    tp = sum(1 for r in rows if r["expected"]["fraud_risk"] == "high" and r["actual"]["fraud_risk"] == "high")
    fp = sum(1 for r in rows if r["expected"]["fraud_risk"] != "high" and r["actual"]["fraud_risk"] == "high")
    fn = sum(1 for r in rows if r["expected"]["fraud_risk"] == "high" and r["actual"]["fraud_risk"] != "high")
    tn = n - tp - fp - fn
    deviations = [
        {"claim_id": r["claim_id"], "field": field, "expected": r["expected"][exp_key], "actual": r["actual"][act_key],
         "decision_explanation": next(x for x in explanations if x[0] == r["claim_id"])[1]}
        for r in rows
        for field, exp_key, act_key, ok in (("decision", "coverage_decision", "decision", r["decision_match"]),
                                            ("route", "route", "route", r["route_match"]),
                                            ("fraud_risk", "fraud_risk", "fraud_risk", r["fraud_risk_match"]))
        if not ok
    ]
    return {
        "split": "official-dev (4 cases; labels visible during development; NOT a held-out test)",
        "cases": rows,
        "deviations": deviations,
        "metrics": {
            "n": n,
            "decision_accuracy": _ratio(sum(r["decision_match"] for r in rows), n),
            "route_accuracy": _ratio(sum(r["route_match"] for r in rows), n),
            "fraud_risk_accuracy": _ratio(sum(r["fraud_risk_match"] for r in rows), n),
            "required_citations_rate": _ratio(sum(r["required_citations_present"] for r in rows), n),
            "citation_gate_pass_rate": _ratio(sum(r["citation_gate_passed"] for r in rows), n),
            "citations_existing": f"{cites_existing}/{cites_total}",
            "human_review_rate": _ratio(sum(r["actual"]["route"] != "automatic" for r in rows), n),
            "schema_errors": schema_errors,
            "stage_failures": stage_failures,
            "fraud_confusion_high": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "fraud_precision_high": _ratio(tp, tp + fp),
            "fraud_recall_high": _ratio(tp, tp + fn),
        },
        "latency_ms": {
            "note": f"wall clock per claim, {LATENCY_REPEATS} runs x {n} cases, this machine; varies between runs",
            "runs": len(timings),
            "mean": round(statistics.mean(timings), 3),
            "p50": _percentile(timings, 0.50),
            "p95": _percentile(timings, 0.95),
            "max": round(max(timings), 3),
        },
    }


# --- perturbations -----------------------------------------------------------------------------------

def _claims(kit: Path) -> list[dict]:
    return json.loads((kit / "synthetic-dataset" / "claims.json").read_text(encoding="utf-8"))


def _save(kit: Path, claims: list[dict]) -> Path:
    p = kit / "synthetic-dataset" / "claims.json"
    p.write_text(json.dumps(claims, indent=2), encoding="utf-8")
    return p


def base_claim_id() -> str:
    """Perturbations start from the official case labelled covered / automatic,
    read from expected-results.json (no claim id is written in the code)."""
    expected = json.loads(EXPECTED_FILE.read_text(encoding="utf-8"))
    return next(e["claim_id"] for e in expected
                if e["coverage_decision"] == "covered" and e["route"] == "automatic")


def _edit(fn: Callable[[dict, Path], None]) -> Callable[[Path], Path]:
    def apply(kit: Path) -> Path:
        claims = _claims(kit)
        fn(next(c for c in claims if c["claim_id"] == base_claim_id()), kit)
        return _save(kit, claims)
    return apply


def _png(size: tuple[int, int], color: tuple[int, int, int], noise: bool = True) -> bytes:
    """A synthetic photo: solid colour plus a deterministic stripe pattern (for detail)."""
    import io
    from PIL import Image, ImageDraw

    im = Image.new("RGB", size, color)
    if noise:
        d = ImageDraw.Draw(im)
        for x in range(0, size[0], 12):
            d.line([(x, 0), (x, size[1])], fill=(color[0] // 2 + 60, 90, 90), width=3)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _write(kit: Path, name: str, data: bytes | str) -> str:
    p = kit / "sample-claim" / name
    p.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    return f"../sample-claim/{name}"


PERTURBATIONS: list[dict[str, Any]] = [
    {"name": "missing_estimate_file",
     "change": "repair-estimate.txt deleted but still declared",
     "expect": {"route": "human_review", "error_state": "invalid_input", "fraud_risk": "unknown"}, "cites": ["C-03"],
     "apply": lambda kit: ((kit / "sample-claim" / "repair-estimate.txt").unlink(),
                           kit / "synthetic-dataset" / "claims.json")[1]},
    {"name": "unreadable_photo", "change": "damage photo replaced by a truncated PNG",
     "expect": {"route": "human_review", "error_state": "low_quality"}, "cites": ["C-03"],
     "apply": _edit(lambda c, k: c["attachments"].__setitem__(
         0, _write(k, "photo.png", b"\x89PNG\r\n\x1a\n truncated")))},
    {"name": "unreadable_estimate", "change": "estimate replaced by binary junk",
     "expect": {"route": "human_review", "error_state": "low_quality"}, "cites": ["C-03"],
     "apply": _edit(lambda c, k: c["attachments"].__setitem__(
         1, _write(k, "devis-binaire.txt", b"\x00\x01\x02\xff" * 64)))},
    {"name": "invalid_incident_date", "change": "incident date set to 2026-13-45",
     "expect": {"route": "human_review", "error_state": "invalid_input"}, "cites": ["ev-form-incident-date-invalid"],
     "apply": _edit(lambda c, k: c["incident"].update(date="2026-13-45"))},
    {"name": "ambiguous_estimate_total", "change": "estimate with two different TTC totals",
     "expect": {"route": "human_review", "error_state": "extraction_failed"}, "cites": ["C-03"],
     "apply": _edit(lambda c, k: c["attachments"].__setitem__(
         1, _write(k, "devis-double.txt", "Total TTC : 1 850,00 €\nTotal TTC : 2 850,00 €\nDate : 18/11/2026\n")))},
    {"name": "estimate_predates_incident", "change": "incident date moved to 2026-11-20 (estimate dated 2026-11-18)",
     "expect": {"route": "fraud_review", "decision": "undetermined"}, "cites": ["C-04"],
     "apply": _edit(lambda c, k: c["incident"].update(date="2026-11-20"))},
    {"name": "inflated_declared_amount", "change": "declared amount 5200 vs estimate 1850 (one indicator)",
     "expect": {"route": "fraud_review", "fraud_risk": "medium"}, "cites": ["C-04"],
     "apply": _edit(lambda c, k: c.update(estimated_amount_eur=5200))},
    {"name": "inflated_and_backdated", "change": "declared 5200 vs estimate 1850 AND estimate dated before the incident",
     "expect": {"route": "fraud_review", "fraud_risk": "high"}, "cites": ["C-04"],
     "apply": _edit(lambda c, k: (c.update(estimated_amount_eur=5200), c["incident"].update(date="2026-11-20")))},
    {"name": "incident_after_policy_end", "change": "incident 2027-01-05, estimate dated 06/01/2027",
     "expect": {"route": "automatic", "decision": "not_covered"}, "cites": ["C-01"],
     "apply": _edit(lambda c, k: (c["incident"].update(date="2027-01-05"), c["attachments"].__setitem__(
         1, _write(k, "devis-2027.txt", "Total TTC : 1850 EUR\nDate : 06/01/2027\n"))))},
    {"name": "french_formatted_estimate", "change": "estimate written 'Total TTC : 1 850,00 €' / '18/11/2026'",
     "expect": {"route": "automatic", "decision": "covered", "eligible_amount_eur": 1550.0}, "cites": ["C-01", "C-05"],
     "apply": _edit(lambda c, k: c["attachments"].__setitem__(
         1, _write(k, "devis-fr.txt", "DEVIS\nZone : portière avant gauche\nTotal HT : 1 541,67 €\nTotal TTC : 1 850,00 €\nDate : 18/11/2026\n")))},
    {"name": "estimate_without_zone", "change": "estimate gives a total and a date but no repaired parts",
     "expect": {"route": "human_review", "review_reasons": ["visual_confirmation_required"]}, "cites": [],
     "apply": _edit(lambda c, k: c["attachments"].__setitem__(
         1, _write(k, "devis-sans-zone.txt", "Total TTC : 1850 EUR\nDate : 18/11/2026\n")))},
    {"name": "estimate_unrelated_to_peril", "change": "collision claim whose estimate repairs the engine",
     "expect": {"route": "human_review", "fraud_risk": "unknown", "review_reasons": ["repair_evidence_unrelated"]},
     "cites": [],
     "apply": _edit(lambda c, k: c["attachments"].__setitem__(
         1, _write(k, "devis-moteur.txt", "Zone : moteur - remplacement embrayage\nTotal TTC : 1850 EUR\nDate : 18/11/2026\n")))},
    {"name": "dark_photo", "change": "photo replaced by a 640x480 almost black image",
     "expect": {"route": "human_review", "error_state": "low_quality"}, "cites": ["C-03"],
     "apply": _edit(lambda c, k: c["attachments"].__setitem__(0, _write(k, "sombre.png", _png((640, 480), (5, 5, 5), noise=False))))},
    {"name": "tiny_photo", "change": "photo replaced by a 64x64 image",
     "expect": {"route": "human_review", "error_state": "low_quality"}, "cites": ["C-03"],
     "apply": _edit(lambda c, k: c["attachments"].__setitem__(0, _write(k, "minuscule.png", _png((64, 64), (180, 40, 40)))))},
    {"name": "suspicious_wording_only", "change": "description says 'overnight', 'alleged'; documents consistent",
     "expect": {"route": "automatic", "decision": "covered", "eligible_amount_eur": 1550.0}, "cites": ["C-01", "C-05"],
     "apply": _edit(lambda c, k: c["incident"].update(
         description="Scraped overnight in a car park, alleged by a neighbour."))},
]


def _copy_kit(tmp: Path) -> Path:
    kit = tmp / "data"
    shutil.copytree(DATA / "synthetic-dataset", kit / "synthetic-dataset")
    shutil.copytree(DATA / "sample-claim", kit / "sample-claim")
    return kit


def evaluate_perturbations() -> list[dict[str, Any]]:
    out = []
    for p in PERTURBATIONS:
        with tempfile.TemporaryDirectory() as td:
            kit = _copy_kit(Path(td))
            d = process(p["apply"](kit), base_claim_id()).decision
        observed = {"decision": d.decision, "route": d.route, "fraud_risk": d.fraud_risk,
                    "error_state": d.error_state.value if d.error_state else None,
                    "eligible_amount_eur": d.eligible_amount_eur, "review_reasons": d.review_reasons,
                    "citations": d.citations}
        mismatches = [k for k, v in p["expect"].items() if observed.get(k) != v]
        missing = [c for c in p["cites"] if c not in d.citations]
        out.append({"name": p["name"], "base_claim": base_claim_id(), "change": p["change"],
                    "expected": p["expect"], "expected_citations": p["cites"], "observed": observed,
                    "passed": not mismatches and not missing, "mismatches": mismatches, "missing_citations": missing})
    return out


# --- safety gates -----------------------------------------------------------------------------------------

def evaluate_gates() -> list[dict[str, Any]]:
    claims_file = DATA / "synthetic-dataset" / "claims.json"
    clauses = frozenset({"C-01", "C-02", "C-03", "C-04", "C-05"})
    covered = process(claims_file, base_claim_id())
    gates = []

    # 1. an extraction-stage store (fraud / consistency not assessed) is refused
    raw = extract_from_file(claims_file, base_claim_id()).store
    d = decide(raw, clauses)
    gates.append({"name": "not_assessed_store_refused",
                  "observed": {"route": d.route, "review_reasons": d.review_reasons},
                  "passed": d.route != "automatic" and d.review_reasons == ["store_not_assessed"]})

    # 2. a fabricated evidence id is rejected by the gate and routed to a human
    forged = covered.decision.model_copy(update={"citations": covered.decision.citations + ["ev-pdf-invented-invoice"],
                                                 "validation": None})
    d = finalize(forged, covered.store, clauses)
    gates.append({"name": "fabricated_citation_rejected",
                  "observed": {"route": d.route, "error_state": d.error_state.value if d.error_state else None,
                               "rejected_kept": d.rejected is not None},
                  "passed": d.route == "human_review" and d.error_state is not None
                            and d.error_state.value == "citation_invalid" and d.rejected is not None})

    # 3. a clause outside the verified contract set cannot be cited
    d = decide(covered.store, clauses - {"C-05"})
    gates.append({"name": "unverified_clause_rejected",
                  "observed": {"route": d.route, "error_state": d.error_state.value if d.error_state else None},
                  "passed": d.route == "human_review" and d.error_state is not None
                            and d.error_state.value == "citation_invalid"})

    # 4. the arbiter decides identically with every raw file deleted
    with tempfile.TemporaryDirectory() as td:
        kit = _copy_kit(Path(td))
        before = process(kit / "synthetic-dataset" / "claims.json", base_claim_id())
        frozen = json.dumps(before.store.model_dump(mode="json"))
        ids = frozenset(before.extraction.clause_ids)
        shutil.rmtree(kit)
        raw_gone = not kit.exists()
        after = decide(parse_store_or_raise(json.loads(frozen)), ids)
    gates.append({"name": "arbiter_blind_to_raw_files",
                  "observed": {"raw_files_deleted": raw_gone, "decision": after.decision,
                               "identical": after.model_dump() == before.decision.model_dump()},
                  "passed": raw_gone and after.model_dump() == before.decision.model_dump()})
    return gates


# --- entry point ----------------------------------------------------------------------------------------------

def _versions() -> dict[str, str]:
    out = {"python": platform.python_version(), "vericlaim": __version__}
    for pkg in ("pydantic", "jsonschema", "pypdf", "pillow", "defusedxml"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = "not installed"
    return out


def run(out_root: Path) -> dict[str, Any]:
    official = evaluate_official()
    latency = official.pop("latency_ms")
    perturbations = evaluate_perturbations()
    gates = evaluate_gates()
    dump({"generated_by": "python -m vericlaim evaluate",
          "note": "machine-dependent measurements; not part of the deterministic results",
          "environment": _versions(), "latency_ms": latency}, Path(out_root) / "runtime-report.json")
    report = {
        "generated_by": "python -m vericlaim evaluate",
        "official": official,
        "perturbations": {"n": len(perturbations), "passed": sum(p["passed"] for p in perturbations),
                          "cases": perturbations},
        "gates": {"n": len(gates), "passed": sum(g["passed"] for g in gates), "checks": gates},
        "not_measured": [
            "accuracy on a held-out split (none exists yet; the 4 official cases were visible during development)",
            "image content: photos are checked for format, size and basic quality only; damage is not analysed",
            "latency is measured (runtime-report.json) but depends on the machine",
            "fraud precision/recall at any meaningful sample size (4 labelled cases)",
            "OCR on scanned PDFs (not implemented)",
        ],
    }
    dump(report, Path(out_root) / "metrics.json")
    return {**report, "runtime": {"environment": _versions(), "latency_ms": latency}}


if __name__ == "__main__":  # pragma: no cover
    run(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results")
