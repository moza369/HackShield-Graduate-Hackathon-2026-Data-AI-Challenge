"""Amount and date parsing: French/English formats, and refusal to guess."""

from datetime import date

import pytest

from vericlaim.textparse import find_amounts, find_dates, parse_iso_date, parse_number


@pytest.mark.parametrize("raw, value", [
    ("1 850,00", 1850.0),            # French, normal space
    ("1 850,00", 1850.0),       # French, no-break space
    ("1 850,00", 1850.0),       # French, narrow no-break space (typographic)
    ("1.850,00", 1850.0),            # German/Belgian style
    ("1,850.00", 1850.0),            # English
    ("1850", 1850.0),
    ("1 850", 1850.0),
    ("1850,5", 1850.5),
    ("0,99", 0.99),
    ("12 345 678,90", 12345678.90),
])
def test_parse_number_formats(raw, value):
    assert parse_number(raw) == pytest.approx(value)


@pytest.mark.parametrize("raw", ["", "abc", "1,8500", "12.34.5", "1,85,0", "--"])
def test_parse_number_refuses_unclear_input(raw):
    assert parse_number(raw) is None


@pytest.mark.parametrize("line, amounts", [
    ("Total TTC : 1 850,00 €", [1850.0]),
    ("Total TTC : 1 850,00 €", [1850.0]),
    ("Montant total TTC: 1850 EUR", [1850.0]),
    ("Total amount due: EUR 1,850.00", [1850.0]),
    ("Net a payer 1850 euros", [1850.0]),
    ("2 x 300 EUR = 600 EUR", [300.0, 600.0]),
])
def test_find_amounts_requires_and_reads_euro_amounts(line, amounts):
    assert find_amounts(line) == pytest.approx(amounts)


@pytest.mark.parametrize("line", ["Total TTC : 1850", "Total: 1 850,00 USD", "Reference DEV-2026"])
def test_find_amounts_ignores_numbers_without_euro_marker(line):
    assert find_amounts(line) == []


@pytest.mark.parametrize("line, expected", [
    ("Date : 18/11/2026", date(2026, 11, 18)),
    ("Date du devis: 2026-11-18", date(2026, 11, 18)),
    ("Date : 18.11.2026", date(2026, 11, 18)),
    ("Date : 18-11-2026", date(2026, 11, 18)),
    ("Fait le 18 novembre 2026", date(2026, 11, 18)),
    ("Fait le 1er décembre 2026", date(2026, 12, 1)),
    ("Estimate date: November 18, 2026", date(2026, 11, 18)),
    ("Date: 18 November 2026", date(2026, 11, 18)),
])
def test_find_dates_formats(line, expected):
    assert [d.value for d in find_dates(line)] == [expected]


@pytest.mark.parametrize("line", [
    "Date : 31/02/2026",     # impossible day
    "Date : 11/18/2026",     # month-first: not re-read, never guessed
    "Date : 2026-13-45",
    "Date : 18 brumaire 2026",
])
def test_find_dates_never_guesses(line):
    assert find_dates(line) == []


def test_form_dates_are_strict_iso():
    assert parse_iso_date("2026-11-17") == date(2026, 11, 17)
    for bad in ["17/11/2026", "2026-13-45", "2026-11-17T10:00", "", None, 20261117]:
        assert parse_iso_date(bad) is None
