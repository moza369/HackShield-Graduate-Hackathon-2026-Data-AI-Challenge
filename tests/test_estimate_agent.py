"""Repair-estimate extraction: French/English formats, exact locations, no guessing."""

from pathlib import Path

import pytest

from conftest import make_pdf
from vericlaim.agents.estimate_agent import extract, zone_tags
from vericlaim.attachments import check_attachment
from vericlaim.ingest import Attachment


def run_doc(tmp_path, name, content):
    path = tmp_path / name
    if isinstance(content, list):          # PDF lines
        make_pdf(path, content)
    else:
        path.write_text(content, encoding="utf-8")
    att = Attachment(declared_path=name, kind="document", path=path, pointer="/0/attachments/0")
    chk = check_attachment(att)
    assert chk.status == "ok", chk.detail
    return {e.evidence_id.split(f"ev-pdf-{Path(name).stem.lower()}-")[1]: e for e in extract(chk)}


FRENCH = """DEVIS DE REPARATION
Référence : DEV-2026-114
Pièces : aile avant gauche, portière avant gauche
Total HT : 1 541,67 €
TVA 20 % : 308,33 €
Total TTC : 1 850,00 €
Date : 18/11/2026
"""


def test_french_estimate_with_comma_decimals_and_slash_date(tmp_path):
    ev = run_doc(tmp_path, "devis.txt", FRENCH)
    amount, date_ev = ev["amount"], ev["date"]
    assert amount.attributes["amount_eur"] == 1850.0
    assert amount.attributes["label_class"] == "ttc"                 # HT and TVA lines ignored
    assert amount.source_ref == "devis.txt#L6"
    assert amount.attributes["source_line"] == "Total TTC : 1 850,00 €"
    assert date_ev.attributes["document_date"] == "2026-11-18"
    assert date_ev.source_ref == "devis.txt#L7"
    assert ev["reference"].attributes["reference"] == "DEV-2026-114"
    assert ev["zone"].attributes["zone"] == "aile avant gauche, portière avant gauche"
    assert ev["zone"].attributes["zone_tags"] == ["door", "front", "left", "wing"]


def test_typographic_spaces_in_french_amounts(tmp_path):
    ev = run_doc(tmp_path, "devis.txt", "Montant total TTC : 12 400,50 €\nDate du devis : 03/12/2026\n")
    assert ev["amount"].attributes["amount_eur"] == 12400.50
    assert ev["date"].attributes["document_date"] == "2026-12-03"


def test_english_estimate(tmp_path):
    text = "REPAIR ESTIMATE\nEstimate no: RE-77\nSubtotal: EUR 1,541.67\nVAT: EUR 308.33\nTotal amount due: EUR 1,850.00\nEstimate date: November 18, 2026\n"
    ev = run_doc(tmp_path, "estimate.txt", text)
    assert ev["amount"].attributes["amount_eur"] == 1850.0
    assert ev["date"].attributes["document_date"] == "2026-11-18"
    assert ev["reference"].attributes["reference"] == "RE-77"


def test_pdf_estimate_cites_page_and_line(tmp_path):
    ev = run_doc(tmp_path, "devis.pdf", ["DEVIS", "Zone : pare-chocs arriere", "Total TTC : 2 300,00 EUR", "Date : 21/11/2026"])
    assert ev["amount"].attributes["amount_eur"] == 2300.0
    assert ev["amount"].source_ref == "devis.pdf#page=1&L=3"
    assert ev["amount"].attributes["page"] == 1
    assert ev["zone"].attributes["zone_tags"] == ["bumper", "rear"]


# --- contradictory or incomplete documents: reported, never resolved by guessing --------

def test_two_different_totals_are_ambiguous_and_carry_no_amount(tmp_path):
    ev = run_doc(tmp_path, "devis.txt", "Total TTC : 1 850,00 €\nTotal TTC : 4 200,00 €\nDate : 18/11/2026\n")
    assert "amount" not in ev
    amb = ev["amount-ambiguous"]
    assert "amount_eur" not in amb.attributes
    assert [c["amount_eur"] for c in amb.attributes["candidates"]] == [1850.0, 4200.0]
    assert amb.attributes["error_state"] == "extraction_failed"


def test_repeated_identical_total_is_not_ambiguous(tmp_path):
    ev = run_doc(tmp_path, "devis.txt", "Total TTC : 1 850,00 €\nNet a payer : 1850 EUR\n")
    assert ev["amount"].attributes["amount_eur"] == 1850.0
    assert ev["amount"].source_ref == "devis.txt#L1"                  # first occurrence cited


@pytest.mark.parametrize("text", [
    "Peinture portiere 400 EUR\nMain d'oeuvre 250 EUR\n",            # line items, no total label
    "Total TTC : 1850\n",                                            # no currency: not assumed
    "Bonjour, voici le devis demande.\n",                            # no figures at all
    "Total HT : 1 541,67 €\n",                                       # pre-tax only
])
def test_no_reliable_total_means_not_found(tmp_path, text):
    ev = run_doc(tmp_path, "devis.txt", text)
    assert "amount" not in ev
    assert ev["amount-not-found"].attributes["error_state"] == "extraction_failed"


def test_two_document_dates_are_ambiguous(tmp_path):
    ev = run_doc(tmp_path, "devis.txt", "Total TTC : 900 EUR\nDate du devis : 18/11/2026\nDate : 20/11/2026\n")
    assert "date" not in ev and ev["date-ambiguous"].attributes["extraction_status"] == "ambiguous"


def test_incident_date_written_on_the_estimate_is_not_the_document_date(tmp_path):
    ev = run_doc(tmp_path, "devis.txt", "Total TTC : 900 EUR\nDate du sinistre : 17/11/2026\n")
    assert "date" not in ev and "date-not-found" in ev


@pytest.mark.parametrize("bad", ["31/02/2026", "11/18/2026", "2026-13-45"])
def test_impossible_or_month_first_dates_are_not_guessed(tmp_path, bad):
    ev = run_doc(tmp_path, "devis.txt", f"Total TTC : 900 EUR\nDate : {bad}\n")
    assert "date" not in ev


def test_scanned_pdf_without_text_layer_is_extraction_failed(tmp_path):
    path = make_pdf(tmp_path / "scan.pdf", [])
    att = Attachment(declared_path="scan.pdf", kind="document", path=path, pointer="/0/attachments/0")
    chk = check_attachment(att)
    assert chk.status == "ok"
    (ev,) = extract(chk)
    assert ev.evidence_id == "ev-pdf-scan-no-text"
    assert ev.attributes["error_state"] == "extraction_failed"


def test_official_estimate_values_and_lines():
    root = Path(__file__).resolve().parents[1]
    path = root / "data" / "sample-claim" / "repair-estimate.txt"
    att = Attachment(declared_path="repair-estimate.txt", kind="document", path=path, pointer="/attachments/3")
    ev = {e.evidence_id: e for e in extract(check_attachment(att))}
    lines = path.read_text(encoding="utf-8").splitlines()
    for e in ev.values():
        n = e.attributes.get("line_no")
        if n:
            assert lines[n - 1].strip() == e.attributes["source_line"]
    assert ev["ev-pdf-repair-estimate-amount"].attributes["amount_eur"] == 1850
    assert ev["ev-pdf-repair-estimate-date"].attributes["document_date"] == "2026-11-18"


def test_zone_tags():
    assert zone_tags("aile avant gauche et portiere avant gauche") == ["door", "front", "left", "wing"]
    assert zone_tags("Rear bumper and tailgate") == ["bumper", "rear"]
    assert zone_tags("moteur - remplacement de l'embrayage") == ["engine"]
    assert zone_tags("") == []
