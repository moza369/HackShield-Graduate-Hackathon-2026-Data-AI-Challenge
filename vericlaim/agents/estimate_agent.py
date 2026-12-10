"""Repair-estimate agent: total amount, estimate date, damaged zone, reference.

Deterministic and line-based. Every extracted value cites its file, page and
line (``source_ref`` = ``devis.txt#L5`` or ``devis.pdf#page=1&L=3``) and keeps
the verbatim line in ``attributes.source_line``.

Never guesses:
* an amount is taken only from a line carrying a total label (TTC first) and a
  euro marker; pre-tax / subtotal / VAT lines are excluded;
* two different totals of the best label class -> an ``ambiguous`` evidence
  that lists both and carries NO ``amount_eur`` (it cannot support a payment);
* a date is taken only from a line labelled as the document date, read
  day-first, and must be a real calendar date;
* nothing found -> an explicit ``not_found`` / ``extraction_failed`` evidence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ..attachments import AttachmentCheck
from ..errors import ErrorState
from ..ingest import Claim, slug
from ..schemas import Evidence, SourceType
from ..textparse import find_amounts, find_dates, normalize_text, strip_accents

# label classes, strongest first (patterns run on normalize_text output)
_TTC = re.compile(r"\b(montant\s+total\s+ttc|total\s+ttc|montant\s+ttc|net\s+a\s+payer|total\s+a\s+payer"
                  r"|grand\s+total|amount\s+due|total\s+amount\s+due|total\s+(?:incl\.?|including)\s+(?:vat|tax(?:es)?))\b")
_GENERIC = re.compile(r"\b(montant\s+total|total|montant|amount)\b")
_EXCLUDED = re.compile(r"\b(ht|hors\s+taxes?|sous[\s-]?total|subtotal|tva|vat|excl\.?|excluding|acompte|deposit|remise|discount)\b")
_DATE_LABEL = re.compile(r"\b(date\s+du\s+devis|date\s+de\s+devis|date\s+d'?emission|date\s+de\s+l'?estimation|estimate\s+date|date\s+of\s+estimate|issued(?:\s+on)?|dated?|date|fait\s+le|le)\b")
_DATE_EXCLUDED = re.compile(r"\b(sinistre|incident|accident|validite|valid\s+until|echeance|due\s+date|naissance)\b")
_ZONE_LINE = re.compile(r"^\s*(zone|zones|pieces?|parts?|elements?|damaged\s+area|area|localisation)\s*[:\-]\s*(?P<v>.+)$", re.I)
_REF_LINE = re.compile(r"\b(reference|ref\.?|devis\s+n[o°]?|estimate\s+(?:no|number|#)|n°)\s*[:\-#]?\s*(?P<v>[A-Za-z0-9][A-Za-z0-9\-_/]{1,40})", re.I)

_SIDE_WORDS = {"left": ("gauche", "left"), "right": ("droite", "droit", "right")}
_AXIS_WORDS = {"front": ("avant", "front", "capot", "hood", "bonnet", "pare-brise", "windshield", "calandre"),
               "rear": ("arriere", "rear", "coffre", "hayon", "trunk", "boot", "tailgate", "lunette")}
_PART_WORDS = {"door": ("portiere", "porte", "door"), "wing": ("aile", "fender", "wing"),
               "bumper": ("pare-chocs", "pare-choc", "parechoc", "bumper"),
               "mirror": ("retroviseur", "mirror"), "glass": ("vitre", "pare-brise", "glass", "windshield"),
               "engine": ("moteur", "engine", "embrayage", "clutch", "boite", "gearbox"),
               "lock": ("serrure", "barillet", "lock")}


@dataclass(frozen=True)
class Line:
    page: Optional[int]       # 1-based for PDFs, None for text files
    number: int               # 1-based line number (within the page for PDFs)
    text: str

    def ref(self, file_name: str) -> str:
        return f"{file_name}#page={self.page}&L={self.number}" if self.page else f"{file_name}#L{self.number}"


def split_lines(text: str, is_pdf: bool) -> list[Line]:
    out: list[Line] = []
    pages = text.split("\f") if is_pdf else [text]
    for p, page_text in enumerate(pages, start=1):
        for n, raw in enumerate(page_text.splitlines(), start=1):
            if raw.strip():
                out.append(Line(page=p if is_pdf else None, number=n, text=raw.strip()))
    return out


def zone_tags(text: str) -> list[str]:
    t = normalize_text(text)
    tags = set()
    for groups in (_SIDE_WORDS, _AXIS_WORDS, _PART_WORDS):
        for tag, words in groups.items():
            if any(re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", t) for w in words):
                tags.add(tag)
    return sorted(tags)


def _amount_candidates(lines: list[Line]) -> tuple[str, list[tuple[Line, float]]]:
    strong, generic = [], []
    for line in lines:
        norm = normalize_text(line.text)
        amounts = find_amounts(line.text)
        if not amounts:
            continue
        if _TTC.search(norm):
            strong += [(line, a) for a in amounts[-1:]]       # the total is the last amount on its line
        elif _GENERIC.search(norm) and not _EXCLUDED.search(norm):
            generic += [(line, a) for a in amounts[-1:]]
    if strong:
        return "ttc", strong
    return ("generic", generic) if generic else ("none", [])


def _date_candidates(lines: list[Line]) -> list[tuple[Line, object]]:
    out = []
    for line in lines:
        norm = normalize_text(line.text)
        if not _DATE_LABEL.search(norm) or _DATE_EXCLUDED.search(norm):
            continue
        for d in find_dates(line.text):
            out.append((line, d))
    return out


OCR_VALUE_CONFIDENCE = 0.65   # values read from OCR text: below every decision threshold (0.7)


def _ocr_summary(stem: str, name: str, res) -> Evidence:
    """One evidence describing the OCR attempt. A usable OCR text sends the claim
    to a human (error_state needs_human_review, through arbiter rule R1)."""
    usable = res.status in ("ok", "low_confidence")
    attrs = {"document": name, "extraction_method": "tesseract_ocr", "ocr_status": res.status,
             "ocr_engine": res.engine, "ocr_languages_used": res.languages_used,
             "ocr_languages_missing": res.languages_missing, "ocr_mean_confidence": res.mean_confidence,
             "ocr_pages": [{"page": p.page, "mean_confidence": p.mean_confidence, "words": p.words} for p in res.pages]}
    if res.detail:
        attrs["ocr_detail"] = res.detail[:300]
    if usable:
        attrs.update(extraction_status="ocr_text", error_state=ErrorState.NEEDS_HUMAN_REVIEW.value)
        text = (f"Le document {name} n'a pas de couche texte : il a ete lu par OCR ({res.engine}, "
                f"langue(s) {'+'.join(res.languages_used)}, confiance moyenne {res.mean_confidence}). "
                "Les valeurs lues par OCR doivent etre confirmees par un gestionnaire.")
    else:
        text = f"OCR non realise ou inexploitable sur {name} ({res.status})."
    return Evidence(evidence_id=f"{stem}-ocr", source_type=SourceType.PDF, source_ref=name, claim=text,
                    confidence=1.0, attributes=attrs)


def extract(check: AttachmentCheck, ai=None, ocr=None) -> list[Evidence]:
    """Evidence for one readable document attachment.

    ``ai`` is an optional ``(mode, LLMEstimateExtractor)`` pair. When given, the
    regex evidence below is produced first and unchanged; the LLM then adds its
    own, separately labelled evidence (see ``vericlaim.llm.evidence``).

    ``ocr`` is an optional ``OCREngine``. It runs only on a PDF whose text layer is
    not usable; its text then goes through the same regex extraction, every value
    is marked ``tesseract_ocr`` and capped at confidence 0.65, and the claim goes
    to a human. OCR never decides anything."""
    from ..ocr import usable_text

    att = check.attachment
    name = Path(att.declared_path).name
    stem = f"ev-pdf-{slug(Path(att.declared_path).stem)}"
    is_pdf = att.path.suffix.lower() == ".pdf"
    text = check.text or ""
    out: list[Evidence] = []
    method = "pdf_text" if is_pdf else None
    ocr_result, ocr_evidence = None, None
    if is_pdf and ocr is not None and not usable_text(text):
        ocr_result = ocr.ocr_pdf(att.path, check.pages)
        ocr_evidence = _ocr_summary(stem, name, ocr_result)
        if ocr_result.status in ("ok", "low_confidence"):
            text, method = ocr_result.text, "tesseract_ocr"

    def ev(suffix: str, claim_text: str, conf: float, ref: str, **attrs) -> None:
        out.append(Evidence(evidence_id=f"{stem}-{suffix}", source_type=SourceType.PDF, source_ref=ref,
                            claim=claim_text, confidence=conf, attributes={"document": name, **attrs}))

    if not text.strip():
        if ocr_evidence is not None:
            out.append(ocr_evidence)
        ev("no-text", f"Le document {name} ne contient pas de texte exploitable (OCR non disponible a cette etape).",
           1.0, name, extraction_status="no_text_layer", attachment_status="extraction_failed",
           error_state=ErrorState.EXTRACTION_FAILED.value)
        return out

    lines = split_lines(text, is_pdf)

    # --- total amount --------------------------------------------------------
    label_class, cands = _amount_candidates(lines)
    values = sorted({round(v, 2) for _, v in cands})
    if len(values) == 1:
        line, value = next((l, v) for l, v in cands if round(v, 2) == values[0])
        ev("amount", f"Le document {name} indique un montant total de {value:g} EUR (\"{line.text}\").",
           0.95 if label_class == "ttc" else 0.8, line.ref(name),
           amount_eur=value, amount_role="estimate", label_class=label_class,
           source_line=line.text, line_no=line.number, page=line.page)
    elif len(values) > 1:
        ev("amount-ambiguous",
           f"Le document {name} contient plusieurs montants totaux differents ({', '.join(f'{v:g}' for v in values)} EUR) : "
           "aucun n'est retenu.", 1.0, name,
           extraction_status="ambiguous", error_state=ErrorState.EXTRACTION_FAILED.value,
           attachment_status="extraction_failed",
           candidates=[{"amount_eur": v, "line_no": l.number, "page": l.page, "source_line": l.text} for l, v in cands])
    else:
        ev("amount-not-found", f"Aucun montant total en euros n'a ete trouve dans {name}.", 1.0, name,
           extraction_status="not_found", error_state=ErrorState.EXTRACTION_FAILED.value,
           attachment_status="extraction_failed", field="amount_eur")

    # --- document date -----------------------------------------------------------
    dates = _date_candidates(lines)
    distinct = sorted({d.value for _, d in dates})
    if len(distinct) == 1:
        line, d = next((l, d) for l, d in dates if d.value == distinct[0])
        ev("date", f"Le document {name} est date du {d.value.isoformat()} (\"{line.text}\").", 0.95, line.ref(name),
           document_date=d.value.isoformat(), date_format=d.format, source_line=line.text,
           line_no=line.number, page=line.page)
    elif len(distinct) > 1:
        ev("date-ambiguous", f"Le document {name} porte plusieurs dates differentes : aucune n'est retenue.", 1.0, name,
           extraction_status="ambiguous", field="document_date",
           candidates=[{"date": d.value.isoformat(), "line_no": l.number, "source_line": l.text} for l, d in dates])
    else:
        ev("date-not-found", f"Aucune date de document n'a ete trouvee dans {name}.", 1.0, name,
           extraction_status="not_found", field="document_date")

    # --- zone and reference (optional fields: absent means absent) ------------------
    for line in lines:
        m = _ZONE_LINE.match(strip_accents(line.text))
        if m:
            raw = line.text.split(":", 1)[1].strip() if ":" in line.text else m.group("v").strip()
            ev("zone", f"Le document {name} mentionne la zone : {raw}.", 0.9, line.ref(name),
               zone=raw, zone_tags=zone_tags(raw), source_line=line.text, line_no=line.number, page=line.page)
            break
    for line in lines:
        m = _REF_LINE.search(strip_accents(line.text))
        if m:
            ev("reference", f"Reference du document {name} : {m.group('v')}.", 0.9, line.ref(name),
               reference=m.group("v"), source_line=line.text, line_no=line.number, page=line.page)
            break

    if method is not None:          # provenance on PDF evidence; OCR values are capped below decision thresholds
        page_conf = {p.page: p.mean_confidence for p in ocr_result.pages} if method == "tesseract_ocr" else {}
        tagged = []
        for e in out:
            extra = {"extraction_method": method}
            conf = e.confidence
            if method == "tesseract_ocr":
                extra["ocr_page_confidence"] = page_conf.get(e.attributes.get("page"))
                conf = min(conf, OCR_VALUE_CONFIDENCE)
            tagged.append(e.model_copy(update={"confidence": conf, "attributes": {**e.attributes, **extra}}))
        out = tagged
    if ocr_evidence is not None:
        out.append(ocr_evidence)

    if ai is not None:
        from ..llm.evidence import ai_evidences, trigger_for
        mode, extractor = ai
        trigger = trigger_for(mode, out)
        if trigger:
            out += ai_evidences(extractor.extract(text, is_pdf), out, stem, name, trigger)
    return out


def run(claim: Claim, checks: list[AttachmentCheck], ai=None, ocr=None) -> list[Evidence]:
    out: list[Evidence] = []
    for chk in checks:
        if chk.attachment.kind == "document" and chk.status == "ok":
            out += extract(chk, ai, ocr)
    return out
