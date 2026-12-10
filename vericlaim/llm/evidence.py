"""Turn an LLM extraction outcome into evidence, next to the regex evidence.

What AI evidence may and may not do:

* it never replaces or edits regex evidence (the deterministic result is kept as is);
* verified AI values use their own attribute names (``amount_role: estimate_ai``,
  ``ai_document_date``, ``ai_zone`` / ``ai_zone_tags``, ``ai_reference``), which no
  consistency, fraud or arbiter rule reads, and a fixed confidence of 0.6, below
  every decision threshold (0.7). They are proposals shown to the claims handler;
* when regex and AI both produce a value and they differ, a
  ``method_disagreement`` evidence with ``error_state = extraction_failed`` is
  added, which routes the claim to human review (arbiter rule R1);
* when the LLM is unavailable, times out or answers out of schema, one summary
  evidence records it, without an error state: the deterministic path decides alone.

``AI_EVIDENCE_CONFIDENCE`` is a fixed policy value, not a probability. The
provider gives no confidence and none is invented.
"""

from __future__ import annotations

from typing import Any, Optional

from ..errors import ErrorState
from ..schemas import Evidence, SourceType
from .estimate_extractor import FieldResult, LLMOutcome

AI_EVIDENCE_CONFIDENCE = 0.6
CONFIDENCE_NOTE = "not provided by the model; 0.6 is a fixed policy value below every decision threshold"


def _model_attrs(outcome: LLMOutcome) -> dict[str, Any]:
    m = outcome.model or {}
    return {"llm_provider": m.get("provider"), "llm_model": m.get("model"), "llm_model_digest": m.get("digest"),
            "llm_parameter_size": m.get("parameter_size"), "llm_quantization": m.get("quantization")}


def _ref(name: str, r: FieldResult) -> str:
    if r.line_no is None:
        return name
    return f"{name}#page={r.page}&L={r.line_no}" if r.page else f"{name}#L{r.line_no}"


def regex_values(regex: list[Evidence]) -> dict[str, Any]:
    """The single values the regex extractor produced for one document."""
    vals: dict[str, Any] = {}
    for e in regex:
        a = e.attributes
        if a.get("amount_role") == "estimate" and a.get("amount_eur") is not None:
            vals["total_amount"] = (a["amount_eur"], e.evidence_id)
        if a.get("document_date"):
            vals["document_date"] = (a["document_date"], e.evidence_id)
        if a.get("zone_tags") is not None and a.get("zone"):
            vals["damage_zone"] = (set(a["zone_tags"]), e.evidence_id)
        if a.get("reference"):
            vals["reference"] = (a["reference"], e.evidence_id)
    return vals


def needs_fallback(regex: list[Evidence]) -> list[str]:
    """Fields the regex extractor could not settle (missing or ambiguous)."""
    vals = regex_values(regex)
    missing = []
    if "total_amount" not in vals:
        missing.append("total_amount")
    if "document_date" not in vals:
        missing.append("document_date")
    if "damage_zone" not in vals:
        missing.append("damage_zone")
    return missing


def ai_evidences(outcome: LLMOutcome, regex: list[Evidence], stem: str, name: str, trigger: str) -> list[Evidence]:
    out: list[Evidence] = []
    model = _model_attrs(outcome)
    label = model.get("llm_model") or "modele local"

    summary = {"document": name, "extraction_method": "llm", "llm_status": outcome.status, "llm_trigger": trigger,
               "llm_latency_ms": outcome.latency_ms, "llm_confidence": CONFIDENCE_NOTE,
               "ai_fields_verified": outcome.verified, "ai_fields_rejected": outcome.rejected,
               "ai_rejected_candidates": [{"field": n, "value": None if r.value is None else str(r.value)[:120],
                                           "reason": r.reason} for n, r in outcome._flat() if r.status == "rejected"],
               **model}
    if outcome.status == "ok":
        text = (f"Extraction assistee par IA ({label}) sur {name} : {len(outcome.verified)} champ(s) verifie(s) "
                f"contre le texte, {len(outcome.rejected)} rejete(s).")
    else:
        text = (f"Extraction assistee par IA non realisee sur {name} ({outcome.status}) : "
                "seule l'extraction deterministe est utilisee.")
        summary["llm_detail"] = outcome.detail[:300]
    out.append(Evidence(evidence_id=f"{stem}-ai", source_type=SourceType.PDF, source_ref=name, claim=text,
                        confidence=1.0, attributes=summary))
    if outcome.status != "ok":
        return out

    def add(suffix: str, r: FieldResult, claim: str, **attrs) -> str:
        eid = f"{stem}-ai-{suffix}"
        out.append(Evidence(evidence_id=eid, source_type=SourceType.PDF, source_ref=_ref(name, r), claim=claim,
                            confidence=AI_EVIDENCE_CONFIDENCE,
                            attributes={"document": name, "extraction_method": "llm-verified", "quote": r.quote,
                                        "line_no": r.line_no, "page": r.page, **model, **attrs}))
        return eid

    f = outcome.fields
    ai_ids: dict[str, str] = {}
    if f["total_amount"].status == "verified":
        r = f["total_amount"]
        ai_ids["total_amount"] = add("amount", r, f"Montant total propose par l'IA et verifie dans {name} : "
                                                  f"{r.value:g} EUR (a confirmer par un gestionnaire).",
                                     amount_eur=r.value, amount_role="estimate_ai")
    if f["document_date"].status == "verified":
        r = f["document_date"]
        ai_ids["document_date"] = add("date", r, f"Date du document proposee par l'IA et verifiee dans {name} : "
                                                 f"{r.value} (a confirmer).", ai_document_date=r.value)
    if f["damage_zone"].status == "verified":
        r = f["damage_zone"]
        ai_ids["damage_zone"] = add("zone", r, f"Zone endommagee proposee par l'IA et verifiee dans {name} : "
                                               f"{r.value} (a confirmer).",
                                    ai_zone=r.value, ai_zone_tags=r.extra.get("zone_tags", []))
    parts = [p for p in f["repaired_parts"] if p.status == "verified"]
    for i, r in enumerate(parts, start=1):
        add(f"part-{i}", r, f"Piece reparee proposee par l'IA et verifiee dans {name} : {r.value} (a confirmer).",
            ai_part=r.value, ai_part_tags=r.extra.get("zone_tags", []))
    if f["reference"].status == "verified":
        r = f["reference"]
        ai_ids["reference"] = add("reference", r, f"Reference proposee par l'IA et verifiee dans {name} : {r.value}.",
                                  ai_reference=r.value)

    # --- regex vs AI: a disagreement goes to a human ------------------------------------------
    regex = regex_values(regex)
    for fld, ai_id in ai_ids.items():
        if fld not in regex:
            continue
        rv, regex_id = regex[fld]
        av = f[fld].value
        if fld == "total_amount":
            agree = abs(float(rv) - float(av)) <= 0.005
        elif fld == "damage_zone":
            ai_tags = set(f[fld].extra.get("zone_tags", []))
            agree = not (rv and ai_tags) or bool(rv & ai_tags)
            rv, av = sorted(rv), sorted(ai_tags)
        elif fld == "reference":
            agree = str(rv).casefold() == str(av).casefold()
        else:
            agree = str(rv) == str(av)
        if not agree:
            out.append(Evidence(
                evidence_id=f"{stem}-ai-disagreement-{fld.replace('_', '-')}", source_type=SourceType.PDF,
                source_ref=name, confidence=1.0,
                claim=f"L'extraction deterministe et l'extraction IA divergent sur {fld} dans {name} "
                      f"({rv} contre {av}) : verification humaine requise.",
                attributes={"document": name, "field": fld, "regex_value": rv, "ai_value": av,
                            "regex_evidence": regex_id, "ai_evidence": ai_id,
                            "extraction_status": "method_disagreement",
                            "error_state": ErrorState.EXTRACTION_FAILED.value, **model}))
    return out


def trigger_for(mode: str, regex: list[Evidence]) -> Optional[str]:
    """Why the LLM runs on this document, or None if it should not."""
    if mode == "crosscheck":
        return "crosscheck"
    if mode == "fallback":
        missing = needs_fallback(regex)
        return f"regex_incomplete: {', '.join(missing)}" if missing else None
    return None
