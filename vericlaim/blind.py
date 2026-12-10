"""Blind view of an EvidenceStore for the arbiter.

The arbiter must never see raw pieces: no document text, no image, no claim
JSON and no attachment path. Evidence ``source_ref`` values stay (they name a
file and a line, which is what makes a citation verifiable); attributes that
carry a filesystem path are removed.
"""

from __future__ import annotations

from .schemas import EvidenceStore, parse_store_or_raise

FORBIDDEN_ATTRIBUTES = frozenset({"path", "declared_paths", "text_content", "raw_bytes", "file_path"})


def blind_view(store: EvidenceStore) -> EvidenceStore:
    data = store.model_dump(mode="json")
    for ev in data["evidences"]:
        ev["attributes"] = {k: v for k, v in ev["attributes"].items() if k not in FORBIDDEN_ATTRIBUTES}
    return parse_store_or_raise(data)


def leaks(store: EvidenceStore) -> list[str]:
    """Evidence ids that still carry a forbidden attribute."""
    return [e.evidence_id for e in store.evidences if FORBIDDEN_ATTRIBUTES & set(e.attributes)]
