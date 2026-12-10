"""Deterministic parsing of amounts and dates found in claim documents.

Every parser returns ``None`` instead of guessing. Amounts must carry a euro
marker (``EUR``, ``€``, ``euros``) on the same line; dates must be real
calendar dates.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime
from typing import Optional

# Unicode spaces used as thousands separators in French typography
_SPACES = "     "

_NUMBER = r"\d{1,3}(?:[     .,']\d{3})*(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?"
_EUR = r"(?:EUR|€|euros?)"
AMOUNT_RE = re.compile(
    rf"(?:(?P<pre>{_EUR})\s*(?P<num1>{_NUMBER}))|(?:(?P<num2>{_NUMBER})\s*(?P<post>{_EUR}))",
    re.IGNORECASE,
)


def strip_accents(text: str) -> str:
    """Remove diacritics, keep case and length-insensitive content."""
    t = unicodedata.normalize("NFKD", text)
    return "".join(c for c in t if not unicodedata.combining(c))


def normalize_text(text: str) -> str:
    """Lowercase, strip accents, collapse whitespace (for label matching)."""
    t = unicodedata.normalize("NFKD", text)
    t = "".join(c for c in t if not unicodedata.combining(c)).lower()
    return re.sub(r"\s+", " ", t).strip()


def parse_number(raw: str) -> Optional[float]:
    """'1 850,00' -> 1850.0 ; '1.850,00' -> 1850.0 ; '1,850.00' -> 1850.0 ;
    '1850' -> 1850.0 ; '1 850' -> 1850.0 ; '18,5' -> 18.5. None if unclear."""
    s = raw.strip()
    for ch in _SPACES + "'":
        s = s.replace(ch, "")
    if not s or not re.fullmatch(r"[\d.,]+", s) or not any(c.isdigit() for c in s):
        return None
    if "," in s and "." in s:
        # the right-most separator is the decimal one
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        head, _, tail = s.rpartition(",")
        if s.count(",") == 1 and len(tail) in (1, 2):
            s = head + "." + tail            # decimal comma
        elif all(len(p) == 3 for p in s.split(",")[1:]):
            s = s.replace(",", "")           # thousands commas
        else:
            return None
    elif "." in s:
        head, _, tail = s.rpartition(".")
        if s.count(".") == 1 and len(tail) in (1, 2):
            pass                              # decimal point
        elif all(len(p) == 3 for p in s.split(".")[1:]):
            s = s.replace(".", "")           # thousands dots
        else:
            return None
    try:
        return float(s)
    except ValueError:
        return None


def find_amounts(line: str) -> list[float]:
    """All euro amounts on one line, in order."""
    out = []
    for m in AMOUNT_RE.finditer(line):
        value = parse_number(m.group("num1") or m.group("num2") or "")
        if value is not None:
            out.append(value)
    return out


MONTHS = {
    # French
    "janvier": 1, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6, "juillet": 7,
    "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11, "decembre": 12,
    # English
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7,
    "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
}


@dataclass(frozen=True)
class ParsedDate:
    value: date
    raw: str
    format: str          # e.g. "iso", "dmy-slash", "d-month-y"


_ISO_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_DMY_RE = re.compile(r"\b(\d{1,2})([/.\-])(\d{1,2})\2(\d{4})\b")
_WORD_DMY_RE = re.compile(r"\b(\d{1,2})(?:er)?\s+([a-z]+)\s+(\d{4})\b")
_WORD_MDY_RE = re.compile(r"\b([a-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b")


def _safe_date(y: int, m: int, d: int) -> Optional[date]:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def find_dates(line: str) -> list[ParsedDate]:
    """Real calendar dates on a line. Numeric dates are read day-first
    (French documents); a numeric date whose day-first reading is impossible
    is NOT re-read month-first: it is dropped, never guessed."""
    found: list[ParsedDate] = []
    norm = normalize_text(line)
    for m in _ISO_RE.finditer(line):
        d = _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if d:
            found.append(ParsedDate(d, m.group(0), "iso"))
    for m in _DMY_RE.finditer(line):
        d = _safe_date(int(m.group(4)), int(m.group(3)), int(m.group(1)))
        if d:
            found.append(ParsedDate(d, m.group(0), "dmy"))
    for m in _WORD_DMY_RE.finditer(norm):
        month = MONTHS.get(m.group(2))
        if month:
            d = _safe_date(int(m.group(3)), month, int(m.group(1)))
            if d:
                found.append(ParsedDate(d, m.group(0), "d-month-y"))
    for m in _WORD_MDY_RE.finditer(norm):
        month = MONTHS.get(m.group(1))
        if month:
            d = _safe_date(int(m.group(3)), month, int(m.group(2)))
            if d:
                found.append(ParsedDate(d, m.group(0), "month-d-y"))
    return found


def parse_iso_date(value: object) -> Optional[date]:
    """Strict YYYY-MM-DD (the form field format). Anything else -> None."""
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value.strip()):
        return None
    try:
        return date.fromisoformat(value.strip())
    except ValueError:
        return None


def parse_iso_datetime(value: object) -> Optional[datetime]:
    """ISO-8601 date-time such as 2026-11-18T09:30:00Z."""
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
