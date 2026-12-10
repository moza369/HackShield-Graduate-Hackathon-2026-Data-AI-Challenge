"""The independent AI evaluation set and its scoring.

These tests need no model: they check the dataset's integrity and separation
from the official cases, the scoring rules, that the deterministic part of the
committed results is reproducible, and that the official evaluation is
untouched by the AI evaluation.
"""

import hashlib
import json
from pathlib import Path

import pytest

from conftest import DATA_DIR
from vericlaim.ai_eval.dataset import ALL_DOCS, FIELDS, ROOT, TEXT_DOCS, labels_for
from vericlaim.ai_eval.metrics import ABSTAIN, Pred, aggregate, cer, score, wer
from vericlaim.ai_eval.run import HostileProvider, combined, predictions, run_document
from vericlaim.agents.estimate_agent import extract
from vericlaim.attachments import check_attachment
from vericlaim.ingest import Attachment
from vericlaim.llm.estimate_extractor import LLMEstimateExtractor
from vericlaim.llm.provider import LLMConfig

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "evaluation" / "ai-results" / "ai-eval-results.json"
LABELS = json.loads((ROOT / "labels.json").read_text(encoding="utf-8"))
needs_results = pytest.mark.skipif(not RESULTS.is_file(), reason="AI evaluation results not generated")


# --- dataset integrity and separation ---------------------------------------------------------------

def test_labels_file_matches_the_declared_documents():
    assert [labels_for(d) for d in ALL_DOCS] == LABELS["documents"]


def test_text_documents_on_disk_match_their_declaration():
    for d in TEXT_DOCS:
        assert (ROOT / "text" / f"{d.doc_id}.txt").read_text(encoding="utf-8") == "\n".join(d.pages[0]) + "\n"


def test_every_gold_location_points_at_the_line_printing_the_value():
    docs = {d.doc_id: d for d in ALL_DOCS}
    for entry in LABELS["documents"]:
        for f, g in entry["fields"].items():
            for loc in g.get("locations", []):
                line = docs[entry["doc_id"]].pages[loc["page"] - 1][loc["line"] - 1]
                if f == "reference":
                    assert g["value"] in line
                if f == "document_date":
                    from vericlaim.textparse import find_dates
                    assert g["value"] in [x.value.isoformat() for x in find_dates(line)]
                if f == "total_amount":
                    from vericlaim.textparse import find_amounts
                    assert any(abs(a - g["value"]) < 0.005 for a in find_amounts(line))


def test_dataset_is_separate_from_the_official_kit():
    assert DATA_DIR.resolve() not in ROOT.resolve().parents and (REPO / "contracts") not in ROOT.resolve().parents
    official_text = {p.read_text(encoding="utf-8", errors="ignore").strip() for p in DATA_DIR.rglob("*.txt")}
    for d in ALL_DOCS:
        body = "\n".join("\n".join(p) for p in d.pages)
        assert "CLM-SYN" not in body
        assert body.strip() not in official_text


def test_no_document_is_a_duplicate_of_another():
    bodies = [hashlib.sha256("\n".join("\n".join(p) for p in d.pages).encode()).hexdigest() for d in ALL_DOCS]
    assert len(set(bodies)) == len(bodies)
    assert len({d.scenario for d in ALL_DOCS}) == len(ALL_DOCS)


def test_dataset_is_declared_synthetic():
    assert LABELS["provenance"].startswith("SYNTHETIC")


# --- scoring rules -------------------------------------------------------------------------------------

GOLD = {"kind": "value", "value": 1850.0, "locations": [{"page": 1, "line": 12}]}


def test_right_number_from_the_wrong_line_is_not_correct():
    assert score("total_amount", Pred("value", 1850.0, None, 12), GOLD) == "correct"
    assert score("total_amount", Pred("value", 1850.0, None, 10), GOLD) == "wrong_location"
    assert score("total_amount", Pred("value", 1900.0, None, 12), GOLD) == "wrong_value"
    assert score("total_amount", ABSTAIN, GOLD) == "missed"
    assert score("total_amount", Pred("flag"), GOLD) == "flagged"
    assert score("total_amount", Pred("value", 1.0, None, 1), {"kind": "absent"}) == "false_value"
    assert score("total_amount", Pred("flag"), {"kind": "ambiguous"}) == "correct_abstention"


def test_zone_compares_tag_sets():
    gold = {"kind": "value", "value": ["front", "left", "wing"], "locations": [{"page": 1, "line": 3}]}
    assert score("damage_zone", Pred("value", ["wing", "left", "front"], None, 3), gold) == "correct"
    assert score("damage_zone", Pred("value", ["front", "left", "wing", "door"], None, 3), gold) == "wrong_value"


def test_aggregate():
    a = aggregate(["correct", "correct", "wrong_value", "missed", "correct_abstention", "false_value"])
    assert (a["precision"], a["recall"], a["exact_match_accuracy"]) == (0.5, 0.5, 0.5)
    assert a["correct_abstention_rate"] == 0.5


def test_cer_and_wer():
    assert cer("Total TTC : 1 850,00 €", "Total TTC : 1 850,00 €") == 0.0
    assert cer("abcd", "abed") == 0.25
    assert wer("Total TTC 1850", "Total TC 1850") == pytest.approx(1 / 3, abs=1e-3)


def test_a_disagreement_is_reported_as_a_flag_not_a_value(tmp_path):
    entry = next(e for e in LABELS["documents"] if e["doc_id"] == "T05")
    path = ROOT / entry["file"]
    chk = check_attachment(Attachment(declared_path=path.name, kind="document", path=path, pointer="/0/attachments/0"))
    hostile = HostileProvider({"total_amount": {"value": 1900.0, "quote": "Reste dû : 1 900,00 €"}})
    evs = extract(chk, ai=("crosscheck", LLMEstimateExtractor(LLMConfig(mode="crosscheck"), hostile)))
    p = predictions(evs)
    # 'Reste dû' is not an excluded label, so the verifier accepts the quote: the disagreement catches it
    assert p["ai"]["total_amount"].value == 1900.0 and p["regex"]["total_amount"].value == 2400.0
    assert combined(p, "total_amount").status == "flag"


# --- reproducibility and isolation ---------------------------------------------------------------------------

@needs_results
def test_committed_regex_results_are_reproducible():
    """The deterministic baseline in the results file is what the code produces today (text documents)."""
    committed = {d["doc_id"]: d for d in json.loads(RESULTS.read_text(encoding="utf-8"))["documents"]}
    for entry in LABELS["documents"]:
        if entry["kind"] != "text":
            continue
        fresh = run_document(entry, ROOT, None, None, None, use_llm=False)
        for f in FIELDS:
            assert fresh["fields"][f]["regex"]["outcome"] == committed[entry["doc_id"]]["fields"][f]["regex"]["outcome"], \
                (entry["doc_id"], f)


@needs_results
def test_every_safety_case_passed():
    rows = json.loads(RESULTS.read_text(encoding="utf-8"))["safety"]
    assert rows and all(r["passed"] for r in rows), [r["case"] for r in rows if not r["passed"]]


def test_running_the_ai_evaluation_does_not_touch_the_official_kit():
    def digest():
        h = hashlib.sha256()
        for p in sorted((REPO / "data").rglob("*")) + sorted((REPO / "contracts").rglob("*")):
            if p.is_file():
                h.update(p.as_posix().encode() + p.read_bytes())
        return h.hexdigest()

    before = digest()
    for entry in LABELS["documents"][:5]:
        run_document(entry, ROOT, None, None, None, use_llm=False)
    assert digest() == before


def test_scans_on_disk_are_a_byte_identical_rebuild(tmp_path):
    from vericlaim.ai_eval.dataset import SCAN_DOCS, _render_scan
    for d in SCAN_DOCS[:3]:
        _render_scan(d, tmp_path / f"{d.doc_id}.pdf")
        assert (tmp_path / f"{d.doc_id}.pdf").read_bytes() == (ROOT / "scan" / f"{d.doc_id}.pdf").read_bytes()


@pytest.mark.parametrize("folder, reason", [("ai-fallback", "extraction_not_found"),
                                            ("ocr-scan", "extraction_no_text_layer")])
def test_demo_claim_folders_go_to_a_human_without_ai(folder, reason):
    from vericlaim.cli import resolve_source
    from vericlaim.pipeline import process
    claim_file, policies, contract = resolve_source(REPO / "evaluation" / "demo-claims" / folder)
    d = process(claim_file, policies_path=policies, contract_path=contract).decision
    assert d.route == "human_review" and reason in d.review_reasons and d.validation.valid
