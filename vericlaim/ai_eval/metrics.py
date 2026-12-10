"""Scoring for the AI evaluation: strict field matching, CER/WER, aggregation.

A prediction is *correct* only when its value matches AND it is cited from one of
the gold lines (page + line). A right number taken from the wrong line (for
example the deposit line) is ``wrong_location``, not correct.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional

OUTCOMES = ("correct", "wrong_value", "wrong_location", "missed", "flagged",
            "correct_abstention", "false_value")


@dataclass(frozen=True)
class Pred:
    status: str                      # value | abstain | flag
    value: Any = None
    page: Optional[int] = None
    line: Optional[int] = None
    source: Optional[str] = None     # regex | ai


ABSTAIN = Pred("abstain")


def values_equal(field: str, a: Any, b: Any) -> bool:
    if a is None or b is None:
        return False
    if field == "total_amount":
        return abs(float(a) - float(b)) <= 0.005
    if field == "damage_zone":
        return sorted(a) == sorted(b)
    return str(a) == str(b)


def score(field: str, pred: Pred, gold: dict) -> str:
    if gold["kind"] == "value":
        if pred.status == "abstain":
            return "missed"
        if pred.status == "flag":
            return "flagged"
        if not values_equal(field, pred.value, gold["value"]):
            return "wrong_value"
        where = {(loc["page"], loc["line"]) for loc in gold["locations"]}
        if (pred.page or 1, pred.line) not in where:
            return "wrong_location"
        return "correct"
    return "false_value" if pred.status == "value" else "correct_abstention"


def aggregate(outcomes: list[str]) -> dict:
    c = {k: outcomes.count(k) for k in OUTCOMES}
    n = len(outcomes)
    gold_values = c["correct"] + c["wrong_value"] + c["wrong_location"] + c["missed"] + c["flagged"]
    gold_empty = c["correct_abstention"] + c["false_value"]
    answered = c["correct"] + c["wrong_value"] + c["wrong_location"] + c["false_value"]
    precision = c["correct"] / answered if answered else None
    recall = c["correct"] / gold_values if gold_values else None
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else (0.0 if answered else None)
    return {"n": n, "counts": c,
            "exact_match_accuracy": _r((c["correct"] + c["correct_abstention"]) / n) if n else None,
            "precision": _r(precision), "recall": _r(recall), "f1": _r(f1),
            "answered": answered, "gold_values": gold_values, "gold_empty": gold_empty,
            "correct_abstention_rate": _r(c["correct_abstention"] / gold_empty) if gold_empty else None}


def _r(x: Optional[float]) -> Optional[float]:
    return None if x is None else round(x, 3)


# --- OCR text quality ------------------------------------------------------------------------

def _norm_lines(text: str) -> list[str]:
    return [re.sub(r"\s+", " ", l).strip() for l in text.replace("\f", "\n").splitlines() if l.strip()]


def levenshtein(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        cur = [i]
        for j, y in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def cer(reference: str, hypothesis: str) -> float:
    ref, hyp = "\n".join(_norm_lines(reference)), "\n".join(_norm_lines(hypothesis))
    return round(levenshtein(ref, hyp) / max(len(ref), 1), 4)


def wer(reference: str, hypothesis: str) -> float:
    ref, hyp = " ".join(_norm_lines(reference)).split(), " ".join(_norm_lines(hypothesis)).split()
    return round(levenshtein(ref, hyp) / max(len(ref), 1), 4)
