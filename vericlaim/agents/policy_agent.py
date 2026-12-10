"""Policy agent: the insurer's policy record -> contract evidence.

Looks the declared policy id up in ``policies.json`` (exact match, no fuzzy
fallback). It reports facts only: coverage list, effective window, deductible.
Whether the incident falls inside the window is a decision, not extraction.

An unknown policy, an unreadable registry or a malformed record becomes an
explicit evidence carrying ``policy_status`` and ``error_state``; it never
falls back to what the claimant wrote on the form.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from ..errors import ErrorState
from ..ingest import Claim
from ..schemas import Evidence, SourceType
from ..textparse import parse_iso_date


def _ev(eid: str, ref: str, text: str, **attrs) -> Evidence:
    return Evidence(evidence_id=eid, source_type=SourceType.CONTRACT, source_ref=ref,
                    claim=text, confidence=1.0, attributes=attrs)


def load_registry(path: Path) -> tuple[Optional[list[Any]], Optional[str]]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return None, f"policy registry not found: {Path(path).name}"
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        return None, f"policy registry unreadable: {type(e).__name__}"
    if not isinstance(data, list):
        return None, "policy registry is not a JSON array"
    return data, None


def run(claim: Claim, policies_path: Path) -> list[Evidence]:
    name = Path(policies_path).name
    registry, error = load_registry(policies_path)
    if registry is None:
        return [_ev("ev-policy-registry-unavailable", name,
                    f"Le referentiel des polices est indisponible ({error}).",
                    policy_status="registry_unavailable", detail=error,
                    error_state=ErrorState.EXTRACTION_FAILED.value)]
    if claim.policy_id is None:
        return []            # the form agent already reports the missing policy id

    matches = [(i, r) for i, r in enumerate(registry) if isinstance(r, dict) and r.get("policy_id") == claim.policy_id]
    if not matches:
        return [_ev("ev-policy-not-found", f"{claim.source_file}#{claim.pointers['policy_id']}",
                    f"La police {claim.policy_id} est introuvable dans le referentiel {name}.",
                    policy_status="not_found", policy_id=claim.policy_id,
                    error_state=ErrorState.INVALID_INPUT.value)]
    if len(matches) > 1:
        return [_ev("ev-policy-duplicate", name,
                    f"La police {claim.policy_id} apparait {len(matches)} fois dans {name} : aucune n'est retenue.",
                    policy_status="duplicate", policy_id=claim.policy_id,
                    error_state=ErrorState.INVALID_INPUT.value)]

    idx, rec = matches[0]
    pid = claim.policy_id
    out: list[Evidence] = []
    problems: list[str] = []

    coverage = rec.get("coverage")
    if isinstance(coverage, list) and coverage and all(isinstance(c, str) and c for c in coverage):
        out.append(_ev("ev-policy-coverage", f"{name}#/{idx}/coverage",
                       f"La police {pid} ({rec.get('product', 'produit non precise')}) couvre : {', '.join(coverage)}.",
                       coverage=coverage, policy_id=pid, product=rec.get("product")))
    else:
        problems.append("coverage")

    start, end = parse_iso_date(rec.get("effective_from")), parse_iso_date(rec.get("effective_to"))
    if start and end and start <= end:
        out.append(_ev("ev-policy-period", f"{name}#/{idx}/effective_from",
                       f"La police {pid} est valable du {start.isoformat()} au {end.isoformat()}.",
                       effective_from=start.isoformat(), effective_to=end.isoformat(), policy_id=pid))
    else:
        problems.append("effective_period")

    ded = rec.get("deductible_eur")
    if isinstance(ded, (int, float)) and not isinstance(ded, bool) and ded >= 0:
        out.append(_ev("ev-policy-deductible", f"{name}#/{idx}/deductible_eur",
                       f"La franchise de la police {pid} est de {ded:g} EUR.",
                       deductible_eur=float(ded), policy_id=pid))
    else:
        problems.append("deductible_eur")

    if problems:
        out.append(_ev("ev-policy-record-invalid", f"{name}#/{idx}",
                       f"L'enregistrement de la police {pid} est incomplet ou invalide : {', '.join(problems)}.",
                       policy_status="invalid_record", invalid_fields=problems, policy_id=pid,
                       error_state=ErrorState.EXTRACTION_FAILED.value))
    return out
