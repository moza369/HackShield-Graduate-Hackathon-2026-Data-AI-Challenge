"""Consistency auditor: compares extracted facts across pieces. Rules only.

Reads the EvidenceStore and nothing else. Evidence is found by attribute
(``amount_role``, ``incident_date``, ``document_date`` ...), never by claim id.

Every signal has a *category*:

* ``inconsistency``: the pieces disagree. Reported and cited, never weighted as
  fraud, because an honest mistake (wrong attachment, second quote, typo)
  explains it as well as bad faith.
* ``suspicious_indicator``: a recognised fraud pattern about the CLAIMED damage
  (inflation beyond the documented repair, an estimate for that damage dated
  before the incident, a claim declared before the incident, late reporting).
  Weighted by the fraud aggregator; never proof.

Rules (each signal cites every evidence it compares):

    signal                                category              strength
    estimate_unrelated_to_declared_event  inconsistency         strong   estimate repairs parts the declared
                                                                         peril cannot involve
    amount_mismatch                       suspicious_indicator  strong   declared amount > related estimate by > 20 %
    document_predates_incident            suspicious_indicator  strong   a document about the declared damage is
                                                                         dated before the incident
    declaration_before_incident           suspicious_indicator  strong   claim declared before the incident date
    late_declaration                      suspicious_indicator  weak     declared > 30 days after the incident
    amount_below_estimate                 inconsistency         weak     declared amount < related estimate by > 20 %
    conflicting_estimates                 inconsistency         weak     two related estimates with different totals

A document that does not concern the declared event is reported ONCE (as
``estimate_unrelated_to_declared_event``) and then excluded from the amount and
date comparisons: its amount and its date describe another event, so deriving
further signals from it would count one fact several times.

A value that is missing or low-confidence (< 0.7) never creates a signal.
Status: any strong signal -> inconsistent; only weak -> ambiguous; none -> consistent.
"""

from __future__ import annotations

from datetime import date
from typing import Literal, Optional

from .schemas import Consistency, ConsistencyStatus, Evidence, EvidenceStore, Signal

AMOUNT_TOLERANCE = 0.20
LATE_DECLARATION_DAYS = 30
MIN_CONFIDENCE = 0.7

# repaired-part tags (from the estimate zone) that each declared peril can plausibly involve
PERIL_PARTS: dict[str, frozenset[str]] = {
    "collision": frozenset({"door", "wing", "bumper", "mirror", "glass", "lock"}),
    "mechanical_failure": frozenset({"engine"}),
    "glass": frozenset({"glass"}),
    "theft": frozenset({"lock", "glass", "door"}),
}
PART_TAGS = frozenset().union(*PERIL_PARTS.values())

INCONSISTENCY, SUSPICIOUS = "inconsistency", "suspicious_indicator"
Relation = Literal["related", "unrelated", "unknown"]


def _iso(value: object) -> Optional[date]:
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def _usable(store: EvidenceStore, key: str, **match) -> list[Evidence]:
    return [e for e in store.evidences
            if e.attributes.get(key) is not None and e.confidence >= MIN_CONFIDENCE
            and all(e.attributes.get(k) == v for k, v in match.items())]


def declared_amounts(store: EvidenceStore) -> list[Evidence]:
    return _usable(store, "amount_eur", amount_role="declared")


def estimate_amounts(store: EvidenceStore) -> list[Evidence]:
    return _usable(store, "amount_eur", amount_role="estimate")


def incident_dates(store: EvidenceStore) -> list[Evidence]:
    return [e for e in _usable(store, "incident_date") if _iso(e.attributes["incident_date"])]


def document_dates(store: EvidenceStore) -> list[Evidence]:
    return [e for e in _usable(store, "document_date") if _iso(e.attributes["document_date"])]


def declared_dates(store: EvidenceStore) -> list[Evidence]:
    return [e for e in _usable(store, "declared_date") if _iso(e.attributes["declared_date"])]


def declared_peril(store: EvidenceStore) -> Optional[Evidence]:
    return next(iter(_usable(store, "incident_type")), None)


def document_zone(store: EvidenceStore, document: Optional[str]) -> Optional[Evidence]:
    return next((e for e in _usable(store, "zone_tags") if e.attributes.get("document") == document), None)


def estimate_zone(store: EvidenceStore, estimate: Evidence) -> Optional[Evidence]:
    """The zone evidence extracted from the same document as ``estimate``."""
    return document_zone(store, estimate.attributes.get("document"))


def document_relation(store: EvidenceStore, document: Optional[str]) -> tuple[Relation, Optional[Evidence]]:
    """Does this document repair parts the declared peril can involve?

    'unknown' when the peril has no part list, or the document names no part we
    recognise: the relation is then neither confirmed nor contradicted."""
    peril_ev, zone_ev = declared_peril(store), document_zone(store, document)
    if peril_ev is None or zone_ev is None:
        return "unknown", zone_ev
    allowed = PERIL_PARTS.get(str(peril_ev.attributes["incident_type"]).strip().lower())
    parts = set(zone_ev.attributes["zone_tags"]) & PART_TAGS
    if allowed is None or not parts:
        return "unknown", zone_ev
    return ("related" if parts & allowed else "unrelated"), zone_ev


def estimate_relation(store: EvidenceStore, estimate: Evidence) -> tuple[Relation, Optional[Evidence]]:
    return document_relation(store, estimate.attributes.get("document"))


def comparable_estimates(store: EvidenceStore) -> list[Evidence]:
    """Estimate totals that may describe the declared damage (related or unknown)."""
    return [e for e in estimate_amounts(store) if estimate_relation(store, e)[0] != "unrelated"]


def comparable_document_dates(store: EvidenceStore) -> list[Evidence]:
    return [e for e in document_dates(store) if document_relation(store, e.attributes.get("document"))[0] != "unrelated"]


def audit(store: EvidenceStore) -> Consistency:
    signals: list[Signal] = []
    peril_ev = declared_peril(store)

    # -- documents about another event: reported once, then left out of every comparison
    reported: set[str] = set()
    for ev in estimate_amounts(store) + document_dates(store):
        doc = ev.attributes.get("document")
        relation, zone_ev = document_relation(store, doc)
        if relation == "unrelated" and doc not in reported:
            reported.add(doc)
            date_ev = next((d for d in document_dates(store) if d.attributes.get("document") == doc), None)
            dated = f", date du {date_ev.attributes['document_date']}" if date_ev else ""
            signals.append(Signal(
                name="estimate_unrelated_to_declared_event", strength="strong", category=INCONSISTENCY,
                evidence_ids=[peril_ev.evidence_id, zone_ev.evidence_id],
                explanation=f"Le devis {doc} porte sur '{zone_ev.attributes['zone']}'{dated}, sans rapport avec le "
                            f"sinistre declare ('{peril_ev.attributes['incident_type']}') : il ne documente pas le "
                            "dommage declare et n'est pas compare au reste du dossier."))

    # -- amounts: declared figure against estimates that may describe the declared damage
    declared = declared_amounts(store)
    comparable = comparable_estimates(store)
    distinct_totals = sorted({round(e.attributes["amount_eur"], 2) for e in comparable})
    if len(distinct_totals) > 1:
        signals.append(Signal(
            name="conflicting_estimates", strength="weak", category=INCONSISTENCY,
            evidence_ids=[e.evidence_id for e in comparable],
            explanation="Plusieurs devis donnent des totaux differents : "
                        + ", ".join(f"{v:g} EUR" for v in distinct_totals) + "."))
    elif declared and len(distinct_totals) == 1:
        est_ev, dec_ev = comparable[0], declared[0]
        est, dec = est_ev.attributes["amount_eur"], dec_ev.attributes["amount_eur"]
        if est > 0:
            gap = (dec - est) / est
            ids = [dec_ev.evidence_id, est_ev.evidence_id]
            if gap > AMOUNT_TOLERANCE:
                signals.append(Signal(
                    name="amount_mismatch", strength="strong", category=SUSPICIOUS, evidence_ids=ids,
                    explanation=f"Montant declare {dec:g} EUR contre {est:g} EUR au devis (+{gap:.0%})."))
            elif gap < -AMOUNT_TOLERANCE:
                signals.append(Signal(
                    name="amount_below_estimate", strength="weak", category=INCONSISTENCY, evidence_ids=ids,
                    explanation=f"Montant declare {dec:g} EUR inferieur au devis de {est:g} EUR ({gap:.0%})."))

    # -- dates: documents about the declared damage, and the declaration itself
    inc = incident_dates(store)
    if inc:
        inc_ev = inc[0]
        inc_d = _iso(inc_ev.attributes["incident_date"])
        for doc in comparable_document_dates(store):
            doc_d = _iso(doc.attributes["document_date"])
            if doc_d < inc_d:
                signals.append(Signal(
                    name="document_predates_incident", strength="strong", category=SUSPICIOUS,
                    evidence_ids=[inc_ev.evidence_id, doc.evidence_id],
                    explanation=f"Le document {doc.attributes.get('document', '')} est date du {doc_d.isoformat()}, "
                                f"avant le sinistre declare du {inc_d.isoformat()}."))
        for dec in declared_dates(store):
            dec_d = _iso(dec.attributes["declared_date"])
            ids = [inc_ev.evidence_id, dec.evidence_id]
            if dec_d < inc_d:
                signals.append(Signal(
                    name="declaration_before_incident", strength="strong", category=SUSPICIOUS, evidence_ids=ids,
                    explanation=f"Declaration du {dec_d.isoformat()} anterieure au sinistre du {inc_d.isoformat()}."))
            elif (dec_d - inc_d).days > LATE_DECLARATION_DAYS:
                signals.append(Signal(
                    name="late_declaration", strength="weak", category=SUSPICIOUS, evidence_ids=ids,
                    explanation=f"Sinistre declare {(dec_d - inc_d).days} jours apres sa survenance."))

    if any(s.strength == "strong" for s in signals):
        status = ConsistencyStatus.INCONSISTENT
    elif signals:
        status = ConsistencyStatus.AMBIGUOUS
    else:
        status = ConsistencyStatus.CONSISTENT
    return Consistency(status=status, issues=[f"{s.name}: {s.explanation}" for s in signals],
                       details=signals, assessed=True)
