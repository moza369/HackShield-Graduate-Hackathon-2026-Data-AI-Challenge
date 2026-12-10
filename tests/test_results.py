"""Generated results/: complete, schema-valid, correct, and reproducible from the code."""

import json

import jsonschema
import pytest

from conftest import ROOT
from vericlaim import evaluate, results

RESULTS = ROOT / "results"
EXPECTED = {e["claim_id"]: e for e in json.loads((ROOT / "data/synthetic-dataset/expected-results.json").read_text())}
CASES = sorted(EXPECTED) + ["CLM-DEMO-001"]
DETERMINISTIC = ["decision.json", "evidence-store.json", "stages.json"]
# honest outputs that differ from expected-results.json (explained in tests/test_arbiter.py and MIATECH.md)
KNOWN_DEVIATIONS = {("CLM-SYN-004", "fraud_risk"): "unknown"}


@pytest.fixture(scope="module")
def regenerated(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    results.generate(out)
    return out


def test_every_case_has_its_files(regenerated):
    for cid in CASES:
        assert {p.name for p in (regenerated / cid).iterdir()} == {"decision.json", "evidence-store.json", "stages.json"}


def test_every_generated_store_matches_the_official_schema(regenerated, official_schema):
    validator = jsonschema.Draft202012Validator(official_schema)
    for cid in CASES:
        store = json.loads((regenerated / cid / "evidence-store.json").read_text())
        assert list(validator.iter_errors(store)) == [], cid


def test_official_outcomes_and_required_citations(regenerated):
    for cid, exp in EXPECTED.items():
        d = json.loads((regenerated / cid / "decision.json").read_text())
        assert (d["decision"], d["route"]) == (exp["coverage_decision"], exp["route"])
        assert d["fraud_risk"] == KNOWN_DEVIATIONS.get((cid, "fraud_risk"), exp["fraud_risk"])
        assert set(exp["required_citations"]) <= set(d["citations"])
        store_ids = {e["evidence_id"] for e in json.loads((regenerated / cid / "evidence-store.json").read_text())["evidences"]}
        assert all(c in store_ids or c.startswith("C-0") for c in d["citations"])
        assert d["validation"]["valid"] is True


def test_no_automatic_decision_rests_on_an_unassessed_store(regenerated):
    for cid in CASES:
        d = json.loads((regenerated / cid / "decision.json").read_text())
        store = json.loads((regenerated / cid / "evidence-store.json").read_text())
        if d["route"] == "automatic":
            assert store["fraud"]["assessed"] and store["consistency"]["assessed"]


def test_stores_carry_no_file_paths(regenerated):
    for cid in CASES:
        text = (regenerated / cid / "evidence-store.json").read_text()
        assert '"path"' not in text and '"declared_paths"' not in text


def test_summary_and_example_decision(regenerated):
    summary = json.loads((regenerated / "summary.json").read_text())
    assert [r["claim_id"] for r in summary["claims"]] == CASES
    example = json.loads((regenerated / "example-decision.json").read_text())
    assert example["claim_id"] == "CLM-SYN-001" and example["eligible_amount_eur"] == 1550.0
    assert list(example) == results.EXAMPLE_FIELDS


@pytest.mark.parametrize("cid", CASES)
def test_committed_results_are_reproducible(regenerated, cid):
    for name in DETERMINISTIC:
        assert (RESULTS / cid / name).read_text() == (regenerated / cid / name).read_text(), (cid, name)


def test_no_runtime_measurement_in_the_deterministic_artifacts(regenerated):
    for path in regenerated.rglob("*.json"):
        text = path.read_text()
        assert '"ms"' not in text and "latency" not in text, path.name


def test_repeated_generation_is_byte_identical(regenerated, tmp_path):
    results.generate(tmp_path)
    first = sorted(p.relative_to(regenerated) for p in regenerated.rglob("*.json"))
    assert first == sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*.json"))
    for rel in first:
        assert (regenerated / rel).read_bytes() == (tmp_path / rel).read_bytes(), rel


def test_committed_summary_and_example_are_reproducible(regenerated):
    for name in ["summary.json", "example-decision.json"]:
        assert (RESULTS / name).read_text() == (regenerated / name).read_text(), name


@pytest.fixture(scope="module")
def evaluation(tmp_path_factory):
    return evaluate.run(tmp_path_factory.mktemp("eval"))


def test_evaluation_measures_every_perturbation_and_gate(evaluation):
    assert evaluation["perturbations"]["passed"] == evaluation["perturbations"]["n"] == len(evaluate.PERTURBATIONS)
    assert evaluation["gates"]["passed"] == evaluation["gates"]["n"] == 4
    names = {p["name"] for p in evaluation["perturbations"]["cases"]}
    assert {"missing_estimate_file", "unreadable_photo", "invalid_incident_date", "ambiguous_estimate_total",
            "estimate_without_zone", "dark_photo", "tiny_photo", "estimate_unrelated_to_peril"} <= names


def test_evaluation_lists_deviations_from_the_expected_labels(evaluation):
    devs = evaluation["official"]["deviations"]
    assert [(d["claim_id"], d["field"], d["expected"], d["actual"]) for d in devs] == [("CLM-SYN-004", "fraud_risk", "low", "unknown")]
    assert "aucune revue fraude n'est ouverte" in devs[0]["decision_explanation"]


def test_metrics_are_deterministic_and_timings_live_elsewhere(evaluation, tmp_path):
    from vericlaim import evaluate as ev
    ev.run(tmp_path)
    metrics = (tmp_path / "metrics.json").read_text()
    assert '"latency_ms"' not in metrics and '"environment"' not in metrics and '"python"' not in metrics
    runtime = json.loads((tmp_path / "runtime-report.json").read_text())
    assert runtime["latency_ms"]["runs"] == 20 and runtime["latency_ms"]["mean"] > 0
    assert "python" in runtime["environment"]


def test_evaluation_reports_the_split_honestly(evaluation):
    assert "NOT a held-out test" in evaluation["official"]["split"]
    assert evaluation["not_measured"]


def test_committed_metrics_match_a_fresh_evaluation(evaluation):
    committed = json.loads((RESULTS / "metrics.json").read_text())
    for key in ("perturbations", "gates", "not_measured"):
        assert committed[key] == json.loads(json.dumps(evaluation[key])), key
    for key in ("split", "cases", "metrics", "deviations"):
        assert committed["official"][key] == json.loads(json.dumps(evaluation["official"][key])), key
