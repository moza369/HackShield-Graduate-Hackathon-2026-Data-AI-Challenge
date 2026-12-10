"""Form agent: the claim declaration -> evidence, one per field.

Each evidence cites the exact JSON pointer it came from. A missing or invalid
field becomes an explicit evidence (``form_status`` = missing | invalid) that
keeps the raw value, so the arbiter can cite the gap instead of guessing.

Everything here is *declared by the claimant*; nothing is verified. Policy
values written on the form (sample format) are recorded as declarations, never
as the insurer's policy record (that comes from the policy agent).
"""

from __future__ import annotations

from ..errors import ErrorState
from ..ingest import Claim
from ..schemas import Evidence, SourceType

# field -> (evidence id stem, human label)
_FIELD_IDS = {
    "incident.date": ("incident-date", "la date du sinistre"),
    "incident.type": ("incident-type", "le type de sinistre"),
    "incident.description": ("incident-description", "la description du sinistre"),
    "declared_amount": ("declared-amount", "le montant declare"),
    "declared_at": ("declared-at", "la date de declaration"),
    "policy_id": ("policy-id", "le numero de police"),
    "attachments": ("attachments-list", "la liste des pieces jointes"),
}


def _ev(claim: Claim, eid: str, field: str, text: str, **attrs) -> Evidence:
    return Evidence(evidence_id=f"ev-form-{eid}", source_type=SourceType.FORM,
                    source_ref=claim.ref(field), claim=text, confidence=1.0, attributes=attrs)


def run(claim: Claim) -> list[Evidence]:
    out: list[Evidence] = []

    if claim.incident_date is not None:
        out.append(_ev(claim, "incident-date", "incident.date",
                       f"La date du sinistre declaree est le {claim.incident_date.isoformat()}.",
                       incident_date=claim.incident_date.isoformat()))
    if claim.incident_type is not None:
        out.append(_ev(claim, "incident-type", "incident.type",
                       f"Le type de sinistre declare est '{claim.incident_type}'.",
                       incident_type=claim.incident_type))
    if claim.description is not None:
        out.append(_ev(claim, "incident-description", "incident.description",
                       f"Description declaree : {claim.description}",
                       description=claim.description))
    if claim.location is not None:
        out.append(_ev(claim, "incident-location", "incident.location",
                       f"Le lieu declare est : {claim.location}.", location=claim.location))
    if claim.declared_amount_eur is not None:
        out.append(_ev(claim, "declared-amount", "declared_amount",
                       f"Le montant estime declare par l'assure est de {claim.declared_amount_eur:g} EUR.",
                       amount_eur=claim.declared_amount_eur, amount_role="declared"))
    if claim.declared_at is not None:
        out.append(_ev(claim, "declared-at", "declared_at",
                       f"Le sinistre a ete declare le {claim.declared_at.date().isoformat()}.",
                       declared_at=claim.declared_at.isoformat(),
                       declared_date=claim.declared_at.date().isoformat()))
    if claim.policy_id is not None:
        out.append(_ev(claim, "policy-id", "policy_id",
                       f"La police declaree est {claim.policy_id}.", policy_id=claim.policy_id))
    if claim.declared_coverage is not None:
        out.append(_ev(claim, "declared-coverage", "policy.coverage",
                       f"Garantie declaree sur le formulaire (non verifiee) : {claim.declared_coverage}.",
                       declared_coverage=claim.declared_coverage))
    if claim.declared_deductible_eur is not None:
        out.append(_ev(claim, "declared-deductible", "policy.deductible",
                       f"Franchise declaree sur le formulaire (non verifiee) : {claim.declared_deductible_eur:g} EUR.",
                       declared_deductible_eur=claim.declared_deductible_eur))
    if claim.reported_by is not None:
        out.append(_ev(claim, "reported-by", "reported_by",
                       f"Declaration faite par : {claim.reported_by}.", reported_by=claim.reported_by))

    kinds = sorted({a.kind for a in claim.attachments})
    out.append(_ev(claim, "attachments", "attachments",
                   f"{len(claim.attachments)} piece(s) jointe(s) declaree(s)"
                   + (f" ({', '.join(kinds)})." if kinds else "."),
                   attachment_count=len(claim.attachments),
                   declared_kinds=kinds,
                   declared_paths=[a.declared_path for a in claim.attachments]))

    # explicit evidence for every missing / invalid field: gaps stay citable
    for issue in claim.issues:
        stem, label = _FIELD_IDS.get(issue.field, (issue.field.replace(".", "-").replace("[", "-").replace("]", ""), issue.field))
        attrs = {"form_status": issue.problem, "field": issue.field,
                 "error_state": ErrorState.INVALID_INPUT.value}
        if issue.raw_value is not None:
            attrs["raw_value"] = issue.raw_value if isinstance(issue.raw_value, (str, int, float, bool)) else repr(issue.raw_value)
        text = (f"Le formulaire ne renseigne pas {label}." if issue.problem == "missing"
                else f"Le formulaire contient une valeur invalide pour {label} : {issue.raw_value!r}.")
        out.append(Evidence(evidence_id=f"ev-form-{stem}-{issue.problem}", source_type=SourceType.FORM,
                            source_ref=f"{claim.source_file}#{issue.pointer or ''}", claim=text,
                            confidence=1.0, attributes=attrs))
    return out
