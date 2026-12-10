"""AI and OCR transparency in the view adapter and the Streamlit workspace.

Model and OCR engine are test doubles: no Ollama or Tesseract needed. Expected
values are read from the evidence, not typed in.
"""

import pytest

from conftest import CLAIMS_FILE, make_scanned_pdf, official_claims, write_claims
from test_llm_extraction import FakeProvider, answer
from vericlaim import view
from vericlaim.llm.provider import LLMConfig, ProviderError
from vericlaim.ocr import OCRConfig, OCRResult, PageText

OFFICIAL_ANSWER = answer(1850.0, "Montant total TTC: 1850 EUR", "EUR", "Montant total TTC: 1850 EUR",
                         "2026-11-18", "Date du devis: 2026-11-18", (), "aile avant gauche",
                         "Zone: aile avant gauche et portiere avant gauche", "DEV-001", "Reference: DEV-001")
CROSS = LLMConfig(mode="crosscheck")


def run(cid="CLM-SYN-001", path=CLAIMS_FILE, **kw):
    return view.run(path, cid, **kw)


class FakeOCR:
    def __init__(self, status="ok", text="Zone : portière avant gauche\nTotal TTC : 1 850,00 €\nDate : 18/11/2026",
                 missing=("fra",)):
        self.status, self.text, self.missing = status, text, list(missing)

    def ocr_pdf(self, pdf, pages):
        pages_ = [PageText(1, self.text, 88.5, len(self.text.split()))] if self.status in ("ok", "low_confidence") else []
        return OCRResult(self.status, pages=pages_, engine="tesseract 5.3.4", languages_used=["eng"],
                         languages_missing=self.missing)


@pytest.fixture
def scan_claim(kit):
    claims = official_claims()
    make_scanned_pdf(kit / "sample-claim" / "scan.pdf", [["x"]])
    claims[0]["attachments"][1] = "../sample-claim/scan.pdf"
    return write_claims(kit, claims)


def _estimate_claim(kit, text):
    claims = official_claims()
    (kit / "sample-claim" / "devis.txt").write_text(text, encoding="utf-8")
    claims[0]["attachments"][1] = "../sample-claim/devis.txt"
    return write_claims(kit, claims)


# --- LLM ----------------------------------------------------------------------------------------------

def test_llm_disabled_is_shown_as_disabled():
    ai = run()["ai"]
    assert ai["llm_state"] == "disabled" and ai["ocr_state"] == "disabled" and not ai["llm_documents"]
    assert not ai["human_confirmation_required"]
    assert "cannot approve a claim on its own" in ai["decision_boundary"]
    assert "not calibrated probabilities" in ai["confidence_note"]


def test_llm_completed_shows_model_counts_and_needs_confirmation():
    v = run(llm=CROSS, llm_provider=FakeProvider(OFFICIAL_ANSWER))
    (d,) = v["ai"]["llm_documents"]
    assert d["status"] == "ok" and d["status_label"] == "Completed" and d["model"] == "fake-llm:1"
    assert d["digest"] and d["verified"] == 5 and d["rejected"] == 0 and d["disputed"] == 0
    assert d["proposed"] == 5 and d["trigger"] == "crosscheck"
    assert d["human_confirmation_required"] and v["ai"]["human_confirmation_required"]
    assert v["ai"]["llm_mode"] == "crosscheck"


@pytest.mark.parametrize("cid", ["CLM-SYN-001", "CLM-SYN-002", "CLM-SYN-003", "CLM-SYN-004"])
def test_official_decisions_and_citations_unchanged_with_an_agreeing_model(cid):
    off = run(cid)
    on = run(cid, llm=CROSS, llm_provider=FakeProvider(OFFICIAL_ANSWER if cid != "CLM-SYN-002" else answer()))
    for k in ("decision", "route", "eligible_amount_eur", "citations", "citation_status"):
        assert on["decision"][k] == off["decision"][k], k
    assert on["fraud"]["score"] == off["fraud"]["score"]


@pytest.mark.parametrize("error, label", [
    (ProviderError("unavailable", "connection refused"), "Model unavailable"),
    (ProviderError("timeout", "no answer in 90 s"), "Timed out"),
])
def test_unavailable_and_timeout_are_reported_and_change_nothing(error, label):
    kind = {"info_error": error} if error.kind == "unavailable" else {"error": error}
    v = run(llm=CROSS, llm_provider=FakeProvider(OFFICIAL_ANSWER, **kind))
    (d,) = v["ai"]["llm_documents"]
    assert d["status_label"] == label and d["verified"] == 0 and not d["human_confirmation_required"]
    assert v["decision"]["route"] == run()["decision"]["route"]


def test_fallback_not_needed_is_not_performed():
    v = run(llm=LLMConfig(mode="fallback"), llm_provider=FakeProvider(OFFICIAL_ANSWER))
    assert v["ai"]["llm_state"] == "not_performed" and not v["ai"]["llm_documents"]


def test_disagreement_and_rejected_values_are_visible(kit):
    path = _estimate_claim(kit, "Zone : portière avant gauche\nPrix catalogue : 1 950,00 €\n"
                                "Total TTC : 1 850,00 €\nDate : 18/11/2026\n")
    provider = FakeProvider(answer(1950.0, "Prix catalogue : 1 950,00 €", date="2026-11-08", dq="Date : 18/11/2026"))
    v = view.run(path, "CLM-SYN-001", llm=CROSS, llm_provider=provider)
    (d,) = v["ai"]["llm_documents"]
    assert d["disputed"] == 1 and d["disputes"][0]["field"] == "total_amount"
    assert d["rejected"] == 1 and d["rejected_items"][0]["value"] == "2026-11-08"
    rows = v["provenance"]
    disputed = next(r for r in rows if r["verification"].startswith("Disputed"))
    assert "1850" in disputed["verification"] and "1950" in disputed["verification"]
    assert disputed["note"] == "Sends the claim to a handler"
    rejected = next(r for r in rows if r["verification"].startswith("Rejected"))
    assert rejected["value"] == "2026-11-08" and "cannot be read" in rejected["note"]
    assert v["decision"]["route"] == "human_review"
    assert any(r["label"] == "Regex and AI extraction disagree on a document value" for r in v["review"]["reason_labels"])


def test_provenance_matches_the_evidence():
    v = run(llm=CROSS, llm_provider=FakeProvider(OFFICIAL_ANSWER))
    by_id = {e["evidence_id"]: e for e in v["evidences"]}
    for r in v["provenance"]:
        assert r["reference"] == by_id[r["evidence_id"]]["source_ref"]
    amounts = [r for r in v["provenance"] if r["field"] == "Total amount (EUR)"]
    assert {(r["extractor"], r["reference"], r["confidence"]) for r in amounts} == {
        ("Deterministic rules", "repair-estimate.txt#L5", 0.95), ("Local LLM", "repair-estimate.txt#L5", 0.6)}


# --- OCR ---------------------------------------------------------------------------------------------------

def test_ocr_disabled_on_a_scan(scan_claim):
    v = view.run(scan_claim, "CLM-SYN-001")
    assert v["ai"]["ocr_state"] == "disabled"
    assert any(r["verification"] == "No usable text in the document" for r in v["provenance"])


def test_ocr_read_shows_languages_pages_and_review(scan_claim):
    v = view.run(scan_claim, "CLM-SYN-001", ocr=OCRConfig(enabled=True), ocr_engine=FakeOCR())
    (d,) = v["ai"]["ocr_documents"]
    assert d["status_label"] == "Read" and d["languages_missing"] == ["fra"] and d["languages_used"] == ["eng"]
    assert d["pages"] == [{"page": 1, "mean_confidence": 88.5, "words": len(FakeOCR().text.split())}]
    assert d["human_review_required"]
    assert v["ai"]["human_confirmation_required"]
    amount = next(r for r in v["provenance"] if r["field"] == "Total amount (EUR)")
    assert amount["source"] == "Tesseract OCR" and amount["reference"] == "scan.pdf#page=1&L=2"
    assert amount["confidence"] == 0.65 and "OCR" in amount["verification"]
    assert v["decision"]["route"] == "human_review"


@pytest.mark.parametrize("status, flag", [("empty_output", "unreadable"), ("low_confidence", "low_confidence")])
def test_unreadable_and_low_confidence_ocr(scan_claim, status, flag):
    v = view.run(scan_claim, "CLM-SYN-001", ocr=OCRConfig(enabled=True), ocr_engine=FakeOCR(status=status))
    (d,) = v["ai"]["ocr_documents"]
    assert d[flag] and v["decision"]["route"] == "human_review"


def test_ocr_enabled_without_a_scan_is_not_needed():
    assert run(ocr=OCRConfig(enabled=True))["ai"]["ocr_state"] == "not_needed"


# --- Streamlit -------------------------------------------------------------------------------------------------

st_testing = pytest.importorskip("streamlit.testing.v1")
from conftest import ROOT  # noqa: E402

APP = str(ROOT / "app" / "streamlit_app.py")


def _app(session_views=None, **params):
    at = st_testing.AppTest.from_file(APP, default_timeout=120)
    for k, v in params.items():
        at.query_params[k] = v
    if session_views:
        at.session_state["extra"] = session_views
    return at.run()


def _html(at):
    return " ".join(m.value for m in at.markdown)


def test_workspace_tab_for_a_kit_claim_says_ai_is_disabled():
    at = _app(page="workspace", claim="CLM-SYN-001")
    assert not at.exception
    assert any(t.label == "Extraction & AI" for t in at.tabs)
    html = _html(at)
    assert "Disabled for this claim" in html and "repair-estimate.txt#L5" in html
    assert any("cannot approve a claim on its own" in i.value for i in at.info)
    assert "not calibrated probabilities" in html
    assert "AI extraction off" in html


def test_workspace_shows_model_dispute_and_ocr_warnings(kit, scan_claim):
    ocr_view = view.run(scan_claim, "CLM-SYN-001", ocr=OCRConfig(enabled=True), ocr_engine=FakeOCR())
    path = _estimate_claim(kit, "Zone : portière avant gauche\nPrix catalogue : 1 950,00 €\n"
                                "Total TTC : 1 850,00 €\nDate : 18/11/2026\n")
    ai_view = view.run(path, "CLM-SYN-001", llm=CROSS,
                       llm_provider=FakeProvider(answer(1950.0, "Prix catalogue : 1 950,00 €")))
    extra = [{"key": "AI claim", "source": "test", "origin": "session", "view": ai_view},
             {"key": "OCR claim", "source": "test", "origin": "session", "view": ocr_view}]
    at = _app(extra, page="workspace", claim="AI claim")
    assert not at.exception
    html = _html(at)
    assert "fake-llm:1" in html and "1 proposed · 1 verified · 0 rejected · 1 disputed" in html
    warnings = " ".join(w.value for w in at.warning)
    assert "must confirm them" in warnings and "Disputed total amount (eur)" in warnings
    assert "Disputed: deterministic 1850.0 vs AI 1950.0" in html

    at = _app(extra, page="workspace", claim="OCR claim")
    html = _html(at)
    assert "Tesseract OCR (no text layer in the PDF)" in html and "Missing language packs: <b" in html
    assert "French language pack is not installed" in html and "scan.pdf#page=1&amp;L=2" in html


def test_new_claim_page_handles_missing_ollama_and_tesseract(monkeypatch):
    import streamlit as st
    monkeypatch.setattr(view, "availability", lambda *a, **k: {
        "llm": {"available": False, "model": "qwen3.5:4b", "reason": "unavailable"},
        "ocr": {"available": False, "status": "unavailable", "engine": None, "languages_used": [],
                "languages_missing": ["fra", "eng"], "reason": "tesseract not installed"}})
    st.cache_data.clear()
    at = _app(page="new")
    assert not at.exception
    html = _html(at)
    assert "Local model not available (unavailable)" in html and "OCR not available (tesseract not installed)" in html
    assert next(s for s in at.selectbox if s.key == "opt_llm").disabled
    assert next(c for c in at.checkbox if c.key == "opt_ocr").disabled
    st.cache_data.clear()


def test_new_claim_page_defaults_to_deterministic_only(monkeypatch):
    import streamlit as st
    monkeypatch.setattr(view, "availability", lambda *a, **k: {
        "llm": {"available": True, "model": "qwen3.5:4b", "digest": "d8b0f5e9760c" * 2, "parameter_size": "4.2B",
                "quantization": "Q4_K_M"},
        "ocr": {"available": True, "status": "ok", "engine": "tesseract 5.3.4", "languages_used": ["eng"],
                "languages_missing": ["fra"], "reason": None}})
    st.cache_data.clear()
    at = _app(page="new")
    html = _html(at)
    sel = next(s for s in at.selectbox if s.key == "opt_llm")
    assert sel.value == "off" and not sel.disabled                       # crosscheck never runs by default
    assert not next(c for c in at.checkbox if c.key == "opt_ocr").value
    assert "qwen3.5:4b" in html and "French documents will be read with the English model" in html
    st.cache_data.clear()


def test_tab_url_parameter_opens_the_ai_tab():
    at = _app(page="workspace", claim="CLM-SYN-001", tab="ai")
    assert not at.exception and len(at.tabs) == 6
