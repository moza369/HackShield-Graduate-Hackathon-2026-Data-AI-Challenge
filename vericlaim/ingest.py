"""Claim ingestion for the two official input formats.

* ``data/synthetic-dataset/claims.json``: a JSON array; amount at the top
  level, attachments as relative path strings, ``policy_id`` at the top level.
* ``data/sample-claim/claim.json``: a single object; amount inside
  ``incident``, attachments as ``{"type", "path"}``, policy declared inline.

Both are normalised into ``Claim``. Every field keeps the JSON pointer it came
from (``Claim.pointers``) so evidence can cite ``claims.json#/2/incident/date``.

Rules:
* fatal problems (unreadable JSON, not an object, no claim_id) raise
  ``IngestError`` with ``ErrorState.INVALID_INPUT``;
* field problems (bad date, negative amount, missing description...) never
  stop ingestion and are never repaired: the raw value is kept and a
  ``FieldIssue`` is recorded for the form agent to turn into evidence.
"""

from __future__ import annotations

import json
import re
import unicodedata
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from .errors import ErrorState
from .textparse import parse_iso_date, parse_iso_datetime

IMAGE_EXTENSIONS = {".svg", ".png", ".jpg", ".jpeg", ".webp"}
DOCUMENT_EXTENSIONS = {".txt", ".md", ".pdf"}


class IngestError(Exception):
    def __init__(self, message: str, error_state: ErrorState = ErrorState.INVALID_INPUT):
        self.error_state = error_state
        super().__init__(message)


class FieldIssue(BaseModel):
    field: str                      # dotted name, e.g. "incident.date"
    problem: Literal["missing", "invalid"]
    raw_value: Any = None
    pointer: Optional[str] = None
    message: str


class Attachment(BaseModel):
    declared_path: str
    declared_type: Optional[str] = None
    kind: Literal["image", "document", "unknown"]
    path: Path                       # resolved absolute path
    pointer: str


class Claim(BaseModel):
    claim_id: str
    source_file: str                 # file name used in source_ref, e.g. "claims.json"
    source_path: Path
    source_format: Literal["synthetic", "sample"]
    domain: str = "auto"
    declared_at: Optional[datetime] = None
    incident_date: Optional[date] = None
    incident_type: Optional[str] = None
    description: Optional[str] = None
    location: Optional[str] = None
    declared_amount_eur: Optional[float] = None
    policy_id: Optional[str] = None
    declared_coverage: Optional[str] = None
    declared_deductible_eur: Optional[float] = None
    reported_by: Optional[str] = None
    attachments: list[Attachment] = Field(default_factory=list)
    pointers: dict[str, str] = Field(default_factory=dict)
    issues: list[FieldIssue] = Field(default_factory=list)

    def ref(self, field: str) -> str:
        """source_ref for a field: '<file>#<json pointer>'."""
        return f"{self.source_file}#{self.pointers.get(field, '')}"


def slug(text: str) -> str:
    t = unicodedata.normalize("NFKD", text)
    t = "".join(c for c in t if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9]+", "-", t).strip("-") or "x"


def attachment_kind(path: str, declared_type: Optional[str]) -> str:
    ext = Path(path).suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        return "image"
    if ext in DOCUMENT_EXTENSIONS:
        return "document"
    if declared_type in ("image",):
        return "image"
    if declared_type in ("pdf", "document"):
        return "document"
    return "unknown"


def _read_json(path: Path) -> Any:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError as e:
        raise IngestError(f"claim file not found: {path}") from e
    except (OSError, UnicodeDecodeError) as e:
        raise IngestError(f"claim file unreadable: {path} ({e})") from e
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise IngestError(f"claim file is not valid JSON: {path} ({e.msg}, line {e.lineno})") from e


def _amount(value: Any) -> tuple[Optional[float], Optional[str]]:
    """(amount, problem) - bool, non-number, negative or non-finite are invalid."""
    if value is None:
        return None, "missing"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, "invalid"
    if value != value or value in (float("inf"), float("-inf")) or value < 0:
        return None, "invalid"
    return float(value), None


def _text(value: Any) -> Optional[str]:
    return value.strip() if isinstance(value, str) and value.strip() else None


def parse_claim(raw: Any, source_path: Path, index: Optional[int] = None) -> Claim:
    """Normalise one raw claim object. ``index`` is its position in an array."""
    if not isinstance(raw, dict):
        raise IngestError(f"claim #{index} is not a JSON object")
    base = f"/{index}" if index is not None else ""
    claim_id = _text(raw.get("claim_id"))
    if claim_id is None:
        raise IngestError(f"claim{'' if index is None else f' #{index}'} has no claim_id")

    fmt: Literal["synthetic", "sample"] = "synthetic" if index is not None else "sample"
    incident = raw.get("incident") if isinstance(raw.get("incident"), dict) else {}
    pointers: dict[str, str] = {}
    issues: list[FieldIssue] = []

    def note(field: str, problem: str, rawv: Any, pointer: str, message: str) -> None:
        issues.append(FieldIssue(field=field, problem=problem, raw_value=rawv, pointer=pointer, message=message))

    # incident date (required)
    p = f"{base}/incident/date"
    pointers["incident.date"] = p
    raw_date = incident.get("date")
    incident_date = parse_iso_date(raw_date)
    if raw_date is None:
        note("incident.date", "missing", None, p, "incident date not declared")
    elif incident_date is None:
        note("incident.date", "invalid", raw_date, p, f"incident date '{raw_date}' is not a valid YYYY-MM-DD date")

    # incident type (required for coverage; the sample format has none)
    p = f"{base}/incident/type"
    pointers["incident.type"] = p
    incident_type = _text(incident.get("type"))
    if incident_type is None:
        note("incident.type", "missing", incident.get("type"), p, "incident type not declared")

    # description (required by clause C-03)
    p = f"{base}/incident/description"
    pointers["incident.description"] = p
    description = _text(incident.get("description"))
    if description is None:
        note("incident.description", "missing", incident.get("description"), p, "incident description missing")

    pointers["incident.location"] = f"{base}/incident/location"
    location = _text(incident.get("location"))

    # declared amount: top level (synthetic) or inside incident (sample)
    if "estimated_amount_eur" in raw:
        p, rawv = f"{base}/estimated_amount_eur", raw.get("estimated_amount_eur")
    else:
        p, rawv = f"{base}/incident/estimated_amount_eur", incident.get("estimated_amount_eur")
    pointers["declared_amount"] = p
    declared_amount, problem = _amount(rawv)
    if problem:
        note("declared_amount", problem, rawv, p,
             "declared amount missing" if problem == "missing" else f"declared amount {rawv!r} is not a valid non-negative number")

    # declaration timestamp (optional)
    p = f"{base}/declared_at"
    pointers["declared_at"] = p
    declared_at = parse_iso_datetime(raw.get("declared_at")) if raw.get("declared_at") is not None else None
    if raw.get("declared_at") is not None and declared_at is None:
        note("declared_at", "invalid", raw.get("declared_at"), p, "declared_at is not an ISO date-time")

    # policy: top-level id (synthetic) or inline object (sample)
    policy = raw.get("policy") if isinstance(raw.get("policy"), dict) else {}
    if "policy_id" in raw:
        pointers["policy_id"] = f"{base}/policy_id"
        policy_id = _text(raw.get("policy_id"))
    else:
        pointers["policy_id"] = f"{base}/policy/policy_id"
        policy_id = _text(policy.get("policy_id"))
    if policy_id is None:
        note("policy_id", "missing", None, pointers["policy_id"], "policy id not declared")
    pointers["policy.coverage"] = f"{base}/policy/coverage"
    pointers["policy.deductible"] = f"{base}/policy/deductible_eur"
    declared_coverage = _text(policy.get("coverage"))
    declared_deductible, _ = _amount(policy.get("deductible_eur"))

    pointers["reported_by"] = f"{base}/reported_by"
    pointers["attachments"] = f"{base}/attachments"

    # attachments (paths relative to the claim file's folder)
    attachments: list[Attachment] = []
    raw_atts = raw.get("attachments")
    if raw_atts is None:
        raw_atts = []
    if not isinstance(raw_atts, list):
        note("attachments", "invalid", raw_atts, f"{base}/attachments", "attachments is not a list")
        raw_atts = []
    for i, a in enumerate(raw_atts):
        ap = f"{base}/attachments/{i}"
        if isinstance(a, str):
            dpath, dtype = a, None
        elif isinstance(a, dict) and isinstance(a.get("path"), str):
            dpath, dtype = a["path"], a.get("type") if isinstance(a.get("type"), str) else None
        else:
            note(f"attachments[{i}]", "invalid", a, ap, "attachment entry has no path")
            continue
        attachments.append(Attachment(
            declared_path=dpath, declared_type=dtype, kind=attachment_kind(dpath, dtype),
            path=(source_path.parent / dpath).resolve(), pointer=ap))

    return Claim(
        claim_id=claim_id, source_file=source_path.name, source_path=source_path.resolve(),
        source_format=fmt, domain=_text(raw.get("domain")) or "auto", declared_at=declared_at,
        incident_date=incident_date, incident_type=incident_type, description=description,
        location=location, declared_amount_eur=declared_amount, policy_id=policy_id,
        declared_coverage=declared_coverage, declared_deductible_eur=declared_deductible,
        reported_by=_text(raw.get("reported_by")), attachments=attachments,
        pointers=pointers, issues=issues,
    )


def load_claims(path: str | Path) -> list[Claim]:
    """Every claim in a file (array -> synthetic format, object -> sample format).
    Duplicate claim ids in one file are rejected."""
    p = Path(path)
    data = _read_json(p)
    if isinstance(data, list):
        claims = [parse_claim(item, p, i) for i, item in enumerate(data)]
    elif isinstance(data, dict):
        claims = [parse_claim(data, p)]
    else:
        raise IngestError(f"{p.name}: expected a claim object or an array of claims")
    seen: set[str] = set()
    for c in claims:
        if c.claim_id in seen:
            raise IngestError(f"{p.name}: duplicate claim_id {c.claim_id}")
        seen.add(c.claim_id)
    return claims


def load_claim(path: str | Path, claim_id: Optional[str] = None) -> Claim:
    claims = load_claims(path)
    if claim_id is None:
        if len(claims) != 1:
            raise IngestError(f"{Path(path).name} holds {len(claims)} claims: give a claim_id")
        return claims[0]
    for c in claims:
        if c.claim_id == claim_id:
            return c
    raise IngestError(f"claim {claim_id} not found in {Path(path).name}")
