"""Presentation adapter: PipelineResult -> plain sections for a user interface.

No business logic lives here: every value is read from the pipeline output
(EvidenceStore, Decision, trace). Labels are display text only. This module does
not import Streamlit, so the core package works without the UI installed.

Display rules:
* evidence statements are the extracted findings (``Evidence.claim``); raw
  document lines (``source_line``), free-text descriptions and raw invalid values
  are not exposed as attributes;
* image evidence is shown with its real status: usable but not analysed,
  unusable, or no images. Nothing here can say a photo shows damage.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from .pipeline import PipelineResult, process

ROOT = Path(__file__).resolve().parents[1]

DECISION_LABELS = {"covered": "Covered", "not_covered": "Not covered", "undetermined": "Undetermined"}
ROUTE_LABELS = {"automatic": "Automatic decision", "human_review": "Human review", "fraud_review": "Fraud review"}
RISK_LABELS = {"low": "Low", "medium": "Medium", "high": "High", "unknown": "Unknown"}
VISUAL_LABELS = {
    "no_images": "No photo attached",
    "not_analysed": "Photos usable but not analysed",
    "unusable": "At least one photo is unusable",
}
CONCLUSION_LABELS = {
    "peril_covered": "The declared peril is covered by the policy",
    "peril_excluded": "The declared peril is excluded by the contract",
    "coverage_absent": "The policy lacks the coverage this peril needs",
    "coverage_period": "Incident date checked against the policy period",
    "damage_documented": "The repair estimate documents the declared damage",
    "eligible_amount": "Eligible amount = estimate total - deductible",
    "missing_evidence": "A piece is missing, unreadable or could not be extracted",
    "incomplete_evidence": "No repair estimate supports the claimed amount",
    "amount_contradiction": "Declared amount and estimate disagree",
    "date_contradiction": "A document is dated before the incident",
    "declaration_contradiction": "Declared before the incident date",
    "declaration_delay": "Declared long after the incident",
    "fraud_review_required": "The contract requires a fraud review",
    "ambiguity_review": "Evidence is not conclusive enough for an automatic decision",
}
FRAUD_LIMITATIONS = (
    "The fraud score is the sum of the weights of suspicious indicators found by the checks that ran "
    "(strong 0.40, weak 0.10). It measures how far the pieces contradict the claimed damage; it is not a "
    "probability that anyone lied, and it is never proof. 'High' needs at least two corroborating strong "
    "indicators; 'unknown' means a check could not run. Weights and thresholds are set by reasoning, "
    "not measured on a benchmark."
)
HIDDEN_ATTRIBUTES = {"source_line", "description", "raw_value", "candidates", "text", "sha256", "traceback_tail"}
ERROR_STATE_LABELS = {
    "invalid_input": "Invalid input",
    "low_quality": "Low-quality piece",
    "extraction_failed": "Extraction failed",
    "citation_invalid": "Decision rejected by the citation check",
    "needs_human_review": "Needs human review",
}


def demo_claims() -> list[dict[str, Any]]:
    """The four official synthetic claims and the demo claim, read from the kit files."""
    synthetic = ROOT / "data" / "synthetic-dataset" / "claims.json"
    sample = ROOT / "data" / "sample-claim" / "claim.json"
    out = [{"claim_id": c["claim_id"], "path": synthetic, "claim_param": c["claim_id"], "source": "synthetic-dataset/claims.json"}
           for c in json.loads(synthetic.read_text(encoding="utf-8"))]
    sample_id = json.loads(sample.read_text(encoding="utf-8")).get("claim_id", "sample claim")
    out.append({"claim_id": sample_id, "path": sample, "claim_param": None, "source": "sample-claim/claim.json"})
    return out


def run(path: str | Path, claim_id: Optional[str] = None, **kwargs) -> dict[str, Any]:
    """Process a claim and return its view. Never raises: errors become a view.
    ``llm`` (LLMConfig) and ``ocr`` (OCRConfig) are passed to the pipeline; both off by default."""
    options = {"llm_mode": getattr(kwargs.get("llm"), "mode", "off") if kwargs.get("llm") else "off",
               "ocr_enabled": bool(getattr(kwargs.get("ocr"), "enabled", False))}
    try:
        return build_view(process(Path(path), claim_id, **kwargs), options)
    except Exception as exc:  # noqa: BLE001 - shown to the user, never a stack trace
        return {"error": f"Processing failed ({type(exc).__name__}): {exc}"}


def _first_attr(store, key: str, **match):
    if store is None:
        return None
    for e in store.evidences:
        if e.attributes.get(key) is not None and all(e.attributes.get(k) == v for k, v in match.items()):
            return e.attributes[key]
    return None


def build_view(result: PipelineResult, options: Optional[dict] = None) -> dict[str, Any]:
    d, store, ext = result.decision, result.store, result.extraction
    cited = set(d.citations)
    used_by: dict[str, list[str]] = {}
    for concl in d.conclusions:
        for cid in concl.citations:
            used_by.setdefault(cid, []).append(concl.kind)

    if d.validation is None:
        citation_status = "not_applicable"
    elif d.rejected is not None:
        citation_status = "rejected"
    else:
        citation_status = "passed" if d.validation.valid else "rejected"

    evidences = []
    for e in (store.evidences if store else []):
        if e.source_type.value == "contract" and e.attributes.get("clause_id"):
            continue                                     # clauses have their own section
        evidences.append({
            "evidence_id": e.evidence_id, "source_type": e.source_type.value, "source_ref": e.source_ref or "",
            "statement": e.claim, "confidence": e.confidence, "cited": e.evidence_id in cited,
            "used_for": [CONCLUSION_LABELS.get(k, k) for k in used_by.get(e.evidence_id, [])],
            "problem": e.attributes.get("error_state"),
            "attributes": {k: v for k, v in e.attributes.items() if k not in HIDDEN_ATTRIBUTES},
        })

    clauses = []
    for e in (store.by_source("contract") if store else []):
        cid = e.attributes.get("clause_id")
        if not cid:
            continue
        clauses.append({
            "clause_id": cid, "title": e.attributes.get("title", ""), "text": e.claim, "source_ref": e.source_ref or "",
            "cited": cid in cited, "used_for": [CONCLUSION_LABELS.get(k, k) for k in used_by.get(cid, [])],
        })

    details = store.consistency.details if store else []
    weights = {s.name: s.weight for s in (store.fraud.details if store else [])}
    def sig(s):
        return {"name": s.name, "strength": s.strength, "explanation": s.explanation,
                "evidence_ids": s.evidence_ids, "weight": weights.get(s.name)}

    photos = []
    for e in (store.evidences if store else []):
        a = e.attributes
        if a.get("visual_status"):
            photos.append({"file": a.get("document"), "evidence_id": e.evidence_id, "format": a.get("image_format"),
                           "width": a.get("width"), "height": a.get("height"),
                           "quality": a.get("quality_status"), "visual_status": a.get("visual_status"),
                           "mean_luminance": a.get("mean_luminance"), "edge_variance": a.get("edge_variance"),
                           "damage_assessment": a.get("damage_assessment")})
        elif a.get("kind") == "image" and a.get("attachment_status") not in (None, "ok"):
            photos.append({"file": Path(str(a.get("path", e.source_ref or ""))).name, "evidence_id": e.evidence_id,
                           "format": None, "width": None, "height": None, "quality": a.get("attachment_status"),
                           "visual_status": "unusable", "mean_luminance": None, "edge_variance": None,
                           "damage_assessment": "not_performed"})

    problems = [{"evidence_id": e.evidence_id, "statement": e.claim, "error_state": e.attributes["error_state"]}
                for e in (store.evidences if store else []) if "error_state" in e.attributes]

    view = {
        "error": None,
        "header": {
            "claim_id": d.claim_id,
            "incident_type": _first_attr(store, "incident_type"),
            "incident_date": _first_attr(store, "incident_date"),
            "declared_amount_eur": _first_attr(store, "amount_eur", amount_role="declared"),
            "policy_id": _first_attr(store, "policy_id"),
            "extraction": "clean" if ext.clean else "problems found",
            "fatal_error": ext.fatal_error,
            "stages": [{"step": t.step, "status": t.status} for t in result.trace],
        },
        "decision": {
            "decision": d.decision, "decision_label": DECISION_LABELS[d.decision],
            "route": d.route, "route_label": ROUTE_LABELS[d.route],
            "eligible_amount_eur": d.eligible_amount_eur, "confidence": d.confidence,
            "error_state": d.error_state.value if d.error_state else None,
            "error_state_label": ERROR_STATE_LABELS.get(d.error_state.value) if d.error_state else None,
            "explanation": d.explanation, "citation_status": citation_status,
            "citations": d.citations, "conclusions": [
                {"kind": c.kind, "label": CONCLUSION_LABELS.get(c.kind, c.kind), "citations": c.citations}
                for c in d.conclusions],
            "rule_path": d.rule_path,
            "validation_issues": [{"code": i.code.value, "message": i.message}
                                  for i in (d.validation.issues if d.validation else [])],
        },
        "evidences": evidences,
        "clauses": clauses,
        "inconsistencies": [sig(s) for s in details if s.category != "suspicious_indicator"],
        "indicators": [sig(s) for s in details if s.category == "suspicious_indicator"],
        "fraud": {
            "score": d.fraud_score, "risk": d.fraud_risk, "risk_label": RISK_LABELS[d.fraud_risk],
            "basis": d.fraud_risk_basis,
            "checks_run": store.fraud.checks_run if store else [],
            "checks_skipped": store.fraud.checks_skipped if store else [],
            "limitations": FRAUD_LIMITATIONS,
        },
        "photos": {"overall": d.visual_check, "overall_label": VISUAL_LABELS.get(d.visual_check, "Not available"),
                   "items": photos},
        "ai": ai_view(store, options or {"llm_mode": "off", "ocr_enabled": False}),
        "provenance": provenance_rows(store),
        "review": {"needs_human_review": d.needs_human_review, "reasons": d.review_reasons,
                   "reason_labels": [{"code": r, "label": reason_label(r)} for r in d.review_reasons],
                   "problems": problems},
    }
    view["workflow"] = workflow(view)
    view["status"] = status_of(view)
    return view


# ---------------------------------------------------------------------------
# Readable labels (display only; the original codes stay available)
# ---------------------------------------------------------------------------

PERIL_LABELS = {"collision": "Collision", "mechanical_failure": "Mechanical failure", "theft": "Theft",
                "glass": "Glass breakage", "vandalism": "Vandalism"}
SOURCE_LABELS = {"form": "Claim form", "pdf": "Document", "image": "Photo", "contract": "Policy & contract",
                 "audio": "Audio"}
FIELD_LABELS = {"incident.type": "incident type", "incident.date": "incident date",
                "incident.description": "incident description", "declared_amount": "declared amount",
                "declared_at": "declaration date", "policy_id": "policy number", "attachments": "attachment list"}
QUALITY_LABELS = {"ok": "Usable", "too_small": "Too small", "too_dark": "Too dark", "overexposed": "Overexposed",
                  "low_detail": "Almost blank", "not_measured_vector": "Vector illustration (quality not measured)",
                  "unreadable": "Unreadable file", "missing": "Missing file", "empty": "Empty file",
                  "unsupported": "Unsupported format", "outside_root": "Outside the claim folder"}
VISUAL_STATUS_LABELS = {"not_analysed": "Not analysed", "unusable": "Unusable"}
REASON_LABELS = {
    "no_repair_estimate": "No repair estimate in the file",
    "visual_confirmation_required": "Damage needs visual confirmation by a handler",
    "repair_evidence_unrelated": "The repair estimate concerns another event",
    "no_coverage_rule_for_peril": "The contract has no clause for this peril",
    "coverage_unverifiable": "Coverage cannot be verified",
    "period_unverifiable": "Policy period cannot be verified",
    "deductible_unknown": "Policy deductible unknown",
    "store_not_assessed": "Evidence not fully assessed",
    "arbiter_input_not_blind": "Arbiter input contained file references",
    "invalid_clause_ids": "Invalid contract clause identifiers",
    "citation_invalid": "Decision rejected by the citation check",
    "fraud_score": "Fraud score at the review threshold",
    "policy_not_found": "Policy not found in the registry",
    "policy_registry_unavailable": "Policy registry unavailable",
    "policy_duplicate": "Policy listed twice in the registry",
    "policy_invalid_record": "Policy record incomplete",
    "contract_malformed": "Contract clauses malformed",
    "attachment_missing": "A declared attachment is missing",
    "attachment_unreadable": "An attachment is unreadable",
    "attachment_empty": "An attachment is empty",
    "attachment_unsupported": "An attachment has an unsupported format",
    "attachment_outside_root": "An attachment points outside the claim folder",
    "extraction_ambiguous": "The estimate contains conflicting totals",
    "extraction_not_found": "No total found in the estimate",
    "extraction_no_text_layer": "Document has no readable text",
    "extraction_method_disagreement": "Regex and AI extraction disagree on a document value",
    "extraction_ocr_text": "Estimate read by OCR: values must be confirmed by a handler",
    "extraction_failed": "A document could not be extracted",
    "invalid_input": "Invalid input",
    "needs_human_review": "Needs human review",
}
SIGNAL_LABELS = {
    "amount_mismatch": "Declared amount exceeds the estimate",
    "document_predates_incident": "Estimate dated before the incident",
    "declaration_before_incident": "Claim declared before the incident",
    "late_declaration": "Claim declared late",
    "amount_below_estimate": "Declared amount below the estimate",
    "conflicting_estimates": "Estimates with different totals",
    "estimate_unrelated_to_declared_event": "Estimate unrelated to the declared event",
}
CHECK_LABELS = {"declared_vs_estimate_amount": "Declared amount vs repair estimate",
                "document_date_vs_incident": "Document date vs incident date"}
STATUS_STYLES = {
    # key: (label, meaning)
    "covered": ("Covered", "Automatic decision: covered"),
    "not_covered": ("Not covered", "Automatic decision: not covered"),
    "human_review": ("Human review", "Routed to a claims handler"),
    "fraud_review": ("Fraud review", "Routed to a fraud investigator"),
    "rejected": ("Rejected output", "Decision rejected by the citation check; routed to a handler"),
    "error": ("Error", "Processing failed"),
}


def humanize(code: Optional[str]) -> str:
    if not code:
        return ""
    return code.replace("_", " ").replace(".", " ").strip().capitalize()


def reason_label(code: str) -> str:
    """Readable text for a review-reason code; unknown codes are humanised, never dropped."""
    if code in REASON_LABELS:
        return REASON_LABELS[code]
    if code in SIGNAL_LABELS:
        return SIGNAL_LABELS[code]
    prefix, _, rest = code.partition(":")
    if prefix in ("form_missing", "form_invalid"):
        field = FIELD_LABELS.get(rest, humanize(rest).lower())
        return f"Claim form: {field} {'missing' if prefix == 'form_missing' else 'invalid'}"
    if prefix == "agent_failed":
        return f"Extraction step failed ({humanize(rest).lower()})"
    if prefix == "low_confidence":
        return f"Low-confidence evidence ({rest})"
    if code.startswith("image_"):
        return f"Photo {QUALITY_LABELS.get(code[6:], humanize(code[6:])).lower()}"
    return humanize(code)


def check_label(entry: str) -> dict[str, str]:
    """'declared_vs_estimate_amount: why' -> {'check', 'reason'} in readable form."""
    name, _, why = entry.partition(":")
    return {"check": CHECK_LABELS.get(name.strip(), humanize(name)), "reason": why.strip().capitalize(), "code": entry}


def status_of(v: dict) -> str:
    if v.get("error"):
        return "error"
    d = v["decision"]
    if d["citation_status"] == "rejected":
        return "rejected"
    if d["route"] == "fraud_review":
        return "fraud_review"
    if d["route"] == "human_review":
        return "human_review"
    return "covered" if d["decision"] == "covered" else "not_covered"


def summary_row(v: dict, source: str = "") -> dict[str, Any]:
    """One line of the claims list, read from a view."""
    if v.get("error"):
        return {"claim_id": source or "unknown", "incident": "—", "amount": None, "decision": "—", "route": "—",
                "risk": "—", "status": "error", "status_label": STATUS_STYLES["error"][0], "source": source}
    h, d = v["header"], v["decision"]
    status = status_of(v)
    return {"claim_id": h["claim_id"], "incident": PERIL_LABELS.get(h["incident_type"], humanize(h["incident_type"]) or "Not declared"),
            "amount": h["declared_amount_eur"], "decision": d["decision_label"], "route": d["route_label"],
            "risk": v["fraud"]["risk_label"], "status": status, "status_label": STATUS_STYLES[status][0],
            "source": source}


# ---------------------------------------------------------------------------
# Workflow: stages derived from the real trace, rule path and citation check
# ---------------------------------------------------------------------------

EXTRACTION_STEPS = ("form_agent", "attachments", "estimate_agent", "image_agent", "policy_agent", "contract_agent")


def _rule_numbers(rule_path: list[str]) -> set[int]:
    import re
    return {int(m.group(1)) for step in rule_path if (m := re.match(r"R(\d)", step))}


def workflow(v: dict) -> list[dict[str, str]]:
    """Six stages with status completed | issues | skipped | failed and a short, factual detail.

    Nothing here is assumed: each status is read from the pipeline trace, the
    evidence problems, the arbiter's rule path and the citation-check result."""
    h, d = v["header"], v["decision"]
    steps = {s["step"]: s["status"] for s in h["stages"]}
    stages: list[dict[str, str]] = []

    def add(key, label, status, detail):
        stages.append({"key": key, "label": label, "status": status, "detail": detail})

    if h["fatal_error"]:
        add("received", "Claim received", "failed", "The claim file could not be read.")
        for key, label in (("extraction", "Document extraction"), ("validation", "Evidence validation"),
                           ("policy", "Policy assessment"), ("fraud", "Fraud assessment"),
                           ("decision", "Final decision")):
            add(key, label, "skipped", "Not run: the claim was rejected at intake.")
        return stages
    add("received", "Claim received", "completed", f"Claim {h['claim_id']} read and validated.")

    ran = [s for s in EXTRACTION_STEPS if s in steps]
    failed = [s for s in ran if steps[s] != "ok"]
    problems = v["review"]["problems"]
    photos = v["photos"]["items"]
    photo_note = " Photo quality checked; photo content not analysed." if photos else ""
    if failed:
        add("extraction", "Document extraction", "failed", f"{len(failed)} extraction step(s) failed.")
    elif problems:
        add("extraction", "Document extraction", "issues",
            f"{len(v['evidences'])} findings; {len(problems)} piece(s) unusable or incomplete.{photo_note}")
    else:
        add("extraction", "Document extraction", "completed", f"{len(v['evidences'])} findings extracted.{photo_note}")

    if not v["evidences"] and not v["clauses"]:
        add("validation", "Evidence validation", "failed", "No valid EvidenceStore was produced.")
    else:
        add("validation", "Evidence validation", "completed", "EvidenceStore validated (schema, unique ids).")

    rules = _rule_numbers(d["rule_path"])
    if "arbiter" in steps and steps["arbiter"] != "ok":
        add("policy", "Policy assessment", "failed", "The decision step failed.")
    elif 2 in rules:
        outcome = ("Peril excluded or not covered by the policy." if d["decision"] == "not_covered" and 4 not in rules
                   else "Coverage and policy period checked.")
        add("policy", "Policy assessment", "completed", outcome)
    else:
        add("policy", "Policy assessment", "skipped", "Not reached: the file was routed to a handler first.")

    if steps.get("assessment") == "ok":
        f = v["fraud"]
        detail = f"Risk {f['risk_label'].lower()} (score {f['score']:.2f})." if f["score"] is not None else "Assessed."
        if f["risk"] == "unknown":
            detail += " Some checks could not run."
        add("fraud", "Fraud assessment", "completed", detail)
    elif steps.get("assessment"):
        add("fraud", "Fraud assessment", "failed", "Consistency and fraud assessment failed.")
    else:
        add("fraud", "Fraud assessment", "skipped", "Not run.")

    if d["citation_status"] == "passed":
        add("decision", "Final decision", "completed", f"{d['decision_label']} · {d['route_label']}. Citations verified.")
    elif d["citation_status"] == "rejected":
        add("decision", "Final decision", "failed", "Decision rejected by the citation check; routed to a handler.")
    elif "arbiter" in steps and steps["arbiter"] != "ok":
        add("decision", "Final decision", "failed", "The decision step failed; routed to a handler.")
    else:
        add("decision", "Final decision", "skipped", f"No automatic decision content. {d['route_label']}.")
    return stages


# ---------------------------------------------------------------------------
# Uploads (New claim page)
# ---------------------------------------------------------------------------

# --------------------------------------------------------------------------- AI and OCR transparency

CONFIDENCE_DISCLAIMER = ("Confidence values are fixed policy levels set by VeriClaim, not calibrated probabilities. "
                         "AI-proposed values are set at 0.6 and OCR-read values at most 0.65, below the 0.7 every "
                         "decision rule requires.")
DECISION_BOUNDARY = ("AI and OCR only propose candidate evidence. The decision is made by the deterministic rules "
                     "and the arbiter, then checked by the citation gate. A value read by OCR or proposed by the "
                     "language model cannot approve a claim on its own: OCR text, a disagreement between the AI and "
                     "the deterministic extraction, or an ambiguity sends the claim to a handler.")
LLM_STATUS_LABELS = {"disabled": "Disabled", "ok": "Completed", "unavailable": "Model unavailable",
                     "timeout": "Timed out", "invalid_output": "Invalid model output", "refused": "Refused (host not local)",
                     "skipped": "Skipped (document too long)", "not_performed": "Not performed"}
OCR_STATUS_LABELS = {"ok": "Read", "low_confidence": "Read, low confidence", "empty_output": "Unreadable (no usable text)",
                     "unavailable": "Tesseract unavailable", "no_language": "No OCR language installed",
                     "timeout": "Timed out", "failed": "Failed", "too_many_pages": "Too many pages"}
METHOD_LABELS = {"pdf_text": "PDF text layer", "tesseract_ocr": "Tesseract OCR", "llm-verified": "Local LLM (verified)",
                 "text": "Text file", "llm": "Local LLM"}
_FIELD_KEYS = (("amount_eur", "Total amount (EUR)"), ("document_date", "Document date"), ("zone", "Damage zone"),
               ("reference", "Reference"), ("ai_document_date", "Document date"), ("ai_zone", "Damage zone"),
               ("ai_part", "Repaired part"), ("ai_reference", "Reference"))


_FIELD_NAMES = {"amount_eur": "Total amount (EUR)", "total_amount": "Total amount (EUR)", "currency": "Currency",
                "document_date": "Document date", "damage_zone": "Damage zone", "reference": "Reference",
                "repaired_parts": "Repaired part"}


def field_name(code: Optional[str]) -> str:
    base = (code or "").split("[", 1)[0]
    return _FIELD_NAMES.get(base, humanize(base) or "Document")


def ai_view(store, options: dict) -> dict[str, Any]:
    """LLM and OCR status per document, read from the evidence (no decision logic)."""
    evs = store.evidences if store else []
    llm_docs, ocr_docs = [], []
    for e in evs:
        a = e.attributes
        if a.get("extraction_method") == "llm":
            ids = [x.evidence_id for x in evs if x.evidence_id.startswith(e.evidence_id + "-")]
            disputed = [x for x in evs if x.evidence_id.startswith(e.evidence_id + "-disagreement")]
            verified = a.get("ai_fields_verified") or []
            rejected = a.get("ai_rejected_candidates") or [{"field": k, "value": None, "reason": v}
                                                            for k, v in (a.get("ai_fields_rejected") or {}).items()]
            llm_docs.append({
                "document": a.get("document"), "status": a.get("llm_status"),
                "status_label": LLM_STATUS_LABELS.get(a.get("llm_status"), humanize(a.get("llm_status"))),
                "trigger": a.get("llm_trigger"), "model": a.get("llm_model"), "digest": a.get("llm_model_digest"),
                "parameter_size": a.get("llm_parameter_size"), "quantization": a.get("llm_quantization"),
                "latency_ms": a.get("llm_latency_ms"), "proposed": len(verified) + len(rejected),
                "verified": len(verified), "rejected": len(rejected), "rejected_items": rejected,
                "disputed": len(disputed),
                "disputes": [{"field": x.attributes.get("field"), "regex_value": x.attributes.get("regex_value"),
                              "ai_value": x.attributes.get("ai_value"), "evidence_id": x.evidence_id} for x in disputed],
                "detail": a.get("llm_detail"),
                "human_confirmation_required": bool(verified or disputed),
                "evidence_ids": [e.evidence_id] + ids})
        if a.get("extraction_method") == "tesseract_ocr" and "ocr_status" in a:
            st = a["ocr_status"]
            ocr_docs.append({
                "document": a.get("document"), "evidence_id": e.evidence_id, "status": st,
                "status_label": OCR_STATUS_LABELS.get(st, humanize(st)), "engine": a.get("ocr_engine"),
                "languages_used": a.get("ocr_languages_used") or [], "languages_missing": a.get("ocr_languages_missing") or [],
                "mean_confidence": a.get("ocr_mean_confidence"), "pages": a.get("ocr_pages") or [],
                "unreadable": st not in ("ok", "low_confidence"), "low_confidence": st == "low_confidence",
                "detail": a.get("ocr_detail"),
                "human_review_required": True})
    mode = options.get("llm_mode", "off")
    if mode == "off":
        llm_state = "disabled"
    elif llm_docs:
        llm_state = "performed"
    else:
        llm_state = "not_performed"
    ocr_state = "disabled" if not options.get("ocr_enabled") else ("performed" if ocr_docs else "not_needed")
    return {"llm_mode": mode, "llm_state": llm_state, "llm_documents": llm_docs,
            "ocr_enabled": bool(options.get("ocr_enabled")), "ocr_state": ocr_state, "ocr_documents": ocr_docs,
            "human_confirmation_required": any(d["human_confirmation_required"] for d in llm_docs) or bool(ocr_docs and any(not d["unreadable"] for d in ocr_docs)),
            "decision_boundary": DECISION_BOUNDARY, "confidence_note": CONFIDENCE_DISCLAIMER}


def provenance_rows(store) -> list[dict[str, Any]]:
    """Every value extracted from a document, with its method, location and verification status."""
    rows = []
    evs = store.evidences if store else []
    for e in evs:
        a = e.attributes
        if e.source_type.value != "pdf":
            continue
        method = a.get("extraction_method") or ("text" if "line_no" in a or a.get("extraction_status") else None)
        for key, label in _FIELD_KEYS:
            if a.get(key) is None or (key == "amount_eur" and a.get("amount_role") not in ("estimate", "estimate_ai")):
                continue
            ai = method == "llm-verified"
            rows.append({"field": label, "value": a[key], "document": a.get("document"),
                         "source": METHOD_LABELS.get(method, "Deterministic extraction"),
                         "extractor": "Local LLM" if ai else "Deterministic rules",
                         "reference": e.source_ref, "evidence_id": e.evidence_id, "confidence": e.confidence,
                         "verification": ("Verified against a verbatim quotation; needs a handler's confirmation" if ai
                                          else "Read by OCR; needs a handler's confirmation" if method == "tesseract_ocr"
                                          else "Deterministic extraction"),
                         "note": None})
        status = a.get("extraction_status")
        if status in ("ambiguous", "not_found", "method_disagreement", "no_text_layer"):
            label = {"ambiguous": "Ambiguous: several different values, none kept",
                     "not_found": "Not found in the document",
                     "method_disagreement": f"Disputed: deterministic {a.get('regex_value')} vs AI {a.get('ai_value')}",
                     "no_text_layer": "No usable text in the document"}[status]
            fld = a.get("field") or ("total_amount" if "amount" in e.evidence_id else "")
            rows.append({"field": field_name(fld), "value": None, "document": a.get("document"),
                         "source": "Deterministic rules vs local LLM" if status == "method_disagreement"
                         else METHOD_LABELS.get(a.get("extraction_method"), "Deterministic extraction"),
                         "extractor": "Safety check", "reference": e.source_ref, "evidence_id": e.evidence_id,
                         "confidence": e.confidence, "verification": label,
                         "note": "Sends the claim to a handler" if a.get("error_state") else None})
        if method == "llm":
            for r in a.get("ai_rejected_candidates") or []:
                rows.append({"field": field_name(r["field"]), "value": r.get("value"), "document": a.get("document"),
                             "source": "Local LLM", "extractor": "Local LLM", "reference": e.source_ref,
                             "evidence_id": e.evidence_id, "confidence": None,
                             "verification": "Rejected by the verifier, not used",
                             "note": r.get("reason")})
    return rows


def availability(llm_config=None, ocr_config=None) -> dict[str, Any]:
    """Whether the local model and Tesseract can be used. Quick (loopback, short timeouts); never raises."""
    from .llm.provider import LLMConfig, OllamaProvider, ProviderError
    from .ocr import OCRConfig, OCREngine
    out: dict[str, Any] = {}
    cfg = llm_config or LLMConfig(mode="fallback")
    try:
        info = OllamaProvider(cfg).model_info()
        out["llm"] = {"available": True, "model": info.get("model"), "digest": info.get("digest"),
                      "parameter_size": info.get("parameter_size"), "quantization": info.get("quantization")}
    except ProviderError as e:
        out["llm"] = {"available": False, "model": cfg.model, "reason": e.kind}
    except Exception as e:  # noqa: BLE001 - shown as a status, never a trace
        out["llm"] = {"available": False, "model": cfg.model, "reason": type(e).__name__}
    status, used, missing, engine = OCREngine(ocr_config or OCRConfig(enabled=True)).probe()
    out["ocr"] = {"available": status == "ok", "status": status, "engine": engine if status != "unavailable" else None,
                  "languages_used": used, "languages_missing": missing,
                  "reason": engine if status == "unavailable" else None}
    return out


ALLOWED_UPLOAD_SUFFIXES = {".json", ".txt", ".md", ".pdf", ".svg", ".png", ".jpg", ".jpeg", ".webp"}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024


def save_uploads(files: list[tuple[str, bytes]], folder: Path) -> Path:
    """Write uploaded files flat into ``folder`` and return the claim file.

    File names are reduced to their base name (no directories, no traversal).
    The claim file is ``claim.json`` or ``claims.json`` if present, else the only
    other JSON file that is not ``policies.json``. Raises ValueError otherwise."""
    folder.mkdir(parents=True, exist_ok=True)
    names = []
    for raw_name, data in files:
        name = Path(str(raw_name).replace("\\", "/")).name
        if not name or name.startswith("."):
            raise ValueError(f"invalid file name: {raw_name!r}")
        if Path(name).suffix.lower() not in ALLOWED_UPLOAD_SUFFIXES:
            raise ValueError(f"unsupported file type: {name}")
        if len(data) > MAX_UPLOAD_BYTES:
            raise ValueError(f"file too large: {name}")
        (folder / name).write_bytes(data)
        names.append(name)
    for preferred in ("claim.json", "claims.json"):
        if preferred in names:
            return folder / preferred
    candidates = [n for n in names if n.lower().endswith(".json") and n != "policies.json"]
    if len(candidates) == 1:
        return folder / candidates[0]
    raise ValueError("upload one claim JSON file (claim.json or claims.json)" if not candidates
                     else "several JSON files uploaded: name the claim file claim.json or claims.json")


def claim_ids_in(path: Path) -> list[str]:
    """Claim ids a claim file holds (for the picker); [] if it cannot be read."""
    from .ingest import IngestError, load_claims
    try:
        return [c.claim_id for c in load_claims(path)]
    except IngestError:
        return []
