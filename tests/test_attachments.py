"""Attachment validation: missing, unsupported, unreadable, empty, outside root."""

import pytest

from conftest import CLAIMS_FILE, make_pdf, make_png, official_claims, write_claims
from vericlaim.attachments import attachment_evidences, check_attachments
from vericlaim.errors import ErrorState
from vericlaim.extraction import extract_from_file
from vericlaim.ingest import load_claim


def checks_for(kit, mutate, claim_index=0):
    claims = official_claims()
    mutate(claims[claim_index], kit)
    claim = load_claim(write_claims(kit, claims), claims[claim_index]["claim_id"])
    return claim, check_attachments(claim)


def test_official_attachments_are_all_readable(kit):
    claim, checks = checks_for(kit, lambda c, k: None)
    assert [c.status for c in checks] == ["ok", "ok"]
    assert all(c.sha256 and len(c.sha256) == 64 for c in checks)


def test_missing_document(kit):
    def mutate(c, k):
        (k / "sample-claim" / "repair-estimate.txt").unlink()
    claim, checks = checks_for(kit, mutate)
    doc = checks[1]
    assert doc.status == "missing" and doc.error_state is ErrorState.INVALID_INPUT
    ev = attachment_evidences(claim, checks)[1]
    assert ev.source_type.value == "form"                       # the declaration is the only source left
    assert ev.source_ref == "claims.json#/0/attachments/1"
    assert ev.attributes["attachment_status"] == "missing"


def test_unsupported_file_type(kit):
    def mutate(c, k):
        (k / "sample-claim" / "scan.xyz").write_bytes(b"proprietary")
        c["attachments"].append("../sample-claim/scan.xyz")
    _, checks = checks_for(kit, mutate)
    assert checks[2].status == "unsupported" and checks[2].error_state is ErrorState.INVALID_INPUT


@pytest.mark.parametrize("name, content, status", [
    ("photo.png", b"\x89PNG\r\n\x1a\n not really a png", "unreadable"),
    ("photo.jpg", b"\xff\xd8\xff\xe0 truncated", "unreadable"),
    ("damage.svg", b"<svg><title>tronque", "unreadable"),
    ("damage2.svg", b"<html><body/></html>", "unreadable"),
    ("devis.pdf", b"%PDF-1.4 corrupted", "unreadable"),
    ("devis.txt", b"\x00\x01\x02\xff" * 200, "unreadable"),
    ("devis2.txt", b"   \n\n  ", "empty"),
    ("zero.png", b"", "empty"),
])
def test_unreadable_and_empty_files_are_low_quality(kit, name, content, status):
    def mutate(c, k):
        (k / "sample-claim" / name).write_bytes(content)
        c["attachments"] = [f"../sample-claim/{name}"]
    _, checks = checks_for(kit, mutate)
    assert checks[0].status == status
    assert checks[0].error_state is ErrorState.LOW_QUALITY


def test_valid_raster_and_pdf_are_ok(kit):
    def mutate(c, k):
        make_png(k / "sample-claim" / "photo.png")
        make_pdf(k / "sample-claim" / "devis.pdf", ["Total TTC : 1 850,00 EUR"])
        c["attachments"] = ["../sample-claim/photo.png", "../sample-claim/devis.pdf"]
    _, checks = checks_for(kit, mutate)
    assert [c.status for c in checks] == ["ok", "ok"]
    assert checks[0].detail == "image 320x240"
    assert checks[1].pages == 1 and "1 850,00" in checks[1].text


def test_path_outside_the_data_folder_is_refused(kit, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("Total TTC : 99 999 EUR")
    def mutate(c, k):
        c["attachments"] = ["../../secret.txt"]
    claim, checks = checks_for(kit, mutate)
    assert checks[0].status == "outside_root" and checks[0].text is None


def test_same_file_name_twice_gets_distinct_evidence_ids(kit):
    def mutate(c, k):
        (k / "synthetic-dataset" / "repair-estimate.txt").write_text("Total TTC : 10 EUR")
        c["attachments"].append("repair-estimate.txt")
    claim, checks = checks_for(kit, mutate)
    eids = [e.evidence_id for e in attachment_evidences(claim, checks)]
    assert len(eids) == len(set(eids)) == 3


def test_identical_files_share_a_hash_across_claims():
    """SYN-001, SYN-003 and SYN-004 attach the same estimate: the hash records
    it (for the fraud stage); extraction draws no conclusion from it."""
    r1 = extract_from_file(CLAIMS_FILE, "CLM-SYN-001")
    r3 = extract_from_file(CLAIMS_FILE, "CLM-SYN-003")
    h1 = r1.store.get("ev-attachment-repair-estimate").attributes["sha256"]
    h3 = r3.store.get("ev-attachment-repair-estimate").attributes["sha256"]
    assert h1 == h3


def test_missing_document_makes_extraction_unclean(kit):
    (kit / "sample-claim" / "repair-estimate.txt").unlink()
    r = extract_from_file(kit / "synthetic-dataset" / "claims.json", "CLM-SYN-001")
    assert r.store is not None
    assert ErrorState.INVALID_INPUT in r.error_states and not r.clean
    assert not any(e.attributes.get("amount_role") == "estimate" for e in r.store.evidences)
