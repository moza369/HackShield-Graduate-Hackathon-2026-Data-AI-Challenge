"""Attachment validation: does each declared piece exist and can it be read?

Statuses and the ARCHITECTURE.md error state each one maps to:

    ok            -> (none)
    missing       -> invalid_input      declared but absent (incomplete file)
    unsupported   -> invalid_input      file type no agent handles
    outside_root  -> invalid_input      path escapes the allowed data folder
    unreadable    -> low_quality        exists but corrupt / not decodable
    empty         -> low_quality        exists but has no content

This module only checks that a file is usable. It never interprets content:
no damage judgement, and no reading of SVG <title>/<desc> text.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel

from .errors import ErrorState
from .ingest import Attachment, Claim, slug
from .schemas import Evidence, SourceType

Status = Literal["ok", "missing", "unsupported", "outside_root", "unreadable", "empty"]

STATUS_ERROR_STATE: dict[str, Optional[ErrorState]] = {
    "ok": None,
    "missing": ErrorState.INVALID_INPUT,
    "unsupported": ErrorState.INVALID_INPUT,
    "outside_root": ErrorState.INVALID_INPUT,
    "unreadable": ErrorState.LOW_QUALITY,
    "empty": ErrorState.LOW_QUALITY,
}

MAX_BYTES = 25 * 1024 * 1024
CONTROL_CHAR_LIMIT = 0.05      # share of control characters above which text is binary junk


class AttachmentCheck(BaseModel):
    attachment: Attachment
    status: Status
    detail: str
    size_bytes: Optional[int] = None
    sha256: Optional[str] = None
    pages: Optional[int] = None        # PDFs
    text: Optional[str] = None         # decoded text of readable text/PDF documents

    @property
    def error_state(self) -> Optional[ErrorState]:
        return STATUS_ERROR_STATE[self.status]


# --- readers -----------------------------------------------------------------

def _check_text(data: bytes) -> tuple[Status, str, Optional[str]]:
    for enc in ("utf-8-sig", "cp1252"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        return "unreadable", "text is neither UTF-8 nor CP1252", None
    if not text.strip():
        return "empty", "document contains no text", None
    controls = sum(1 for ch in text if ord(ch) < 32 and ch not in "\n\r\t\f")
    if controls / len(text) > CONTROL_CHAR_LIMIT:
        return "unreadable", "document looks binary (control characters)", None
    return "ok", f"text, {len(text)} characters", text


def _check_pdf(path: Path) -> tuple[Status, str, Optional[str], Optional[int]]:
    try:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError
    except ImportError:  # pragma: no cover - pypdf is a declared dependency
        return "unsupported", "pypdf not installed", None, None
    try:
        reader = PdfReader(str(path))
        pages = [(p.extract_text() or "") for p in reader.pages]
    except (PdfReadError, ValueError, KeyError, OSError, TypeError) as e:
        return "unreadable", f"PDF cannot be parsed ({type(e).__name__})", None, None
    except Exception as e:  # pypdf raises varied errors on corrupt input
        return "unreadable", f"PDF cannot be parsed ({type(e).__name__})", None, None
    if not pages:
        return "empty", "PDF has no pages", None, 0
    text = "\f".join(pages)            # form feed marks page breaks
    if not text.strip():
        # a scanned PDF: readable file, but no text layer (OCR is a later stage)
        return "ok", f"PDF, {len(pages)} page(s), no text layer", "", len(pages)
    return "ok", f"PDF, {len(pages)} page(s)", text, len(pages)


def _check_svg(path: Path) -> tuple[Status, str]:
    from defusedxml import ElementTree as SafeET
    from defusedxml.common import DefusedXmlException
    from xml.etree.ElementTree import ParseError

    try:
        root = SafeET.parse(str(path)).getroot()
    except (ParseError, DefusedXmlException) as e:
        return "unreadable", f"SVG is not well-formed or unsafe XML ({type(e).__name__})"
    if not root.tag.endswith("svg"):
        return "unreadable", f"XML root is <{root.tag}>, not <svg>"
    if len(list(root)) == 0:
        return "empty", "SVG has no elements"
    return "ok", "SVG, well-formed"


def _check_raster(path: Path) -> tuple[Status, str]:
    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError:  # pragma: no cover - Pillow is a declared dependency
        return "unsupported", "Pillow not installed"
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:      # verify() invalidates the handle; reopen to decode
            im.load()
            w, h = im.size
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as e:
        return "unreadable", f"image cannot be decoded ({type(e).__name__})"
    if w == 0 or h == 0:
        return "empty", "image has zero size"
    return "ok", f"image {w}x{h}"


# --- public ------------------------------------------------------------------

def check_attachment(att: Attachment, allowed_root: Optional[Path] = None) -> AttachmentCheck:
    path = att.path
    if allowed_root is not None and not path.is_relative_to(allowed_root.resolve()):
        return AttachmentCheck(attachment=att, status="outside_root",
                               detail=f"path resolves outside {allowed_root}")
    if not path.is_file():
        return AttachmentCheck(attachment=att, status="missing", detail="file not found")
    if att.kind == "unknown":
        return AttachmentCheck(attachment=att, status="unsupported",
                               detail=f"unsupported file type '{path.suffix or '(none)'}'")
    size = path.stat().st_size
    if size == 0:
        return AttachmentCheck(attachment=att, status="empty", detail="file is empty", size_bytes=0)
    if size > MAX_BYTES:
        return AttachmentCheck(attachment=att, status="unsupported", size_bytes=size,
                               detail=f"file larger than {MAX_BYTES // (1024 * 1024)} MB")
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    ext = path.suffix.lower()
    text, pages = None, None
    if ext == ".pdf":
        status, detail, text, pages = _check_pdf(path)
    elif ext in (".txt", ".md"):
        status, detail, text = _check_text(data)
    elif ext == ".svg":
        status, detail = _check_svg(path)
    else:
        status, detail = _check_raster(path)
    return AttachmentCheck(attachment=att, status=status, detail=detail, size_bytes=size,
                           sha256=digest, pages=pages, text=text if status == "ok" else None)


def default_allowed_root(claim: Claim) -> Path:
    """Attachments may live anywhere under the folder that holds the claim's
    folder (the kit's ``data/``), and nowhere else."""
    return claim.source_path.parent.parent


def check_attachments(claim: Claim, allowed_root: Optional[Path] = None) -> list[AttachmentCheck]:
    root = allowed_root if allowed_root is not None else default_allowed_root(claim)
    return [check_attachment(a, root) for a in claim.attachments]


_STATUS_TEXT = {
    "ok": "est presente et lisible",
    "missing": "est declaree mais absente du dossier",
    "unsupported": "a un format non pris en charge",
    "outside_root": "pointe hors du dossier autorise",
    "unreadable": "est presente mais illisible ou corrompue",
    "empty": "est presente mais vide",
}


def attachment_evidences(claim: Claim, checks: list[AttachmentCheck]) -> list[Evidence]:
    """One evidence per declared attachment, problems included, so the arbiter
    can cite why a piece is unusable (clause C-03)."""
    out: list[Evidence] = []
    used: set[str] = set()
    for chk in checks:
        att = chk.attachment
        base = f"ev-attachment-{slug(Path(att.declared_path).stem)}"
        eid, n = base, 2
        while eid in used:
            eid, n = f"{base}-{n}", n + 1
        used.add(eid)
        if chk.status in ("missing", "outside_root", "unsupported"):
            source_type, ref = SourceType.FORM, f"{claim.source_file}#{att.pointer}"
        else:
            source_type = SourceType.IMAGE if att.kind == "image" else SourceType.PDF
            ref = Path(att.declared_path).name
        attrs = {
            "attachment_status": chk.status,
            "path": att.declared_path,
            "kind": att.kind,
            "detail": chk.detail,
        }
        if chk.error_state:
            attrs["error_state"] = chk.error_state.value
        if chk.sha256:
            attrs["sha256"] = chk.sha256
            attrs["size_bytes"] = chk.size_bytes
        if chk.pages is not None:
            attrs["pages"] = chk.pages
        out.append(Evidence(
            evidence_id=eid, source_type=source_type, source_ref=ref, confidence=1.0,
            claim=f"La piece jointe {Path(att.declared_path).name} {_STATUS_TEXT[chk.status]} ({chk.detail}).",
            attributes=attrs,
        ))
    return out
