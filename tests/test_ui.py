"""Streamlit demo, driven headless with streamlit.testing (skipped without Streamlit).

Expected values are always read from ``vericlaim.view`` (the pipeline output),
never typed in, so these tests check the interface, not the decisions."""

import json

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from conftest import ROOT  # noqa: E402
from vericlaim import view  # noqa: E402

APP = str(ROOT / "app" / "streamlit_app.py")
CLAIMS = view.demo_claims()
IDS = [c["claim_id"] for c in CLAIMS]
VIEWS = {c["claim_id"]: view.run(c["path"], c["claim_param"]) for c in CLAIMS}


def app(**params):
    at = AppTest.from_file(APP, default_timeout=120)
    for k, v in params.items():
        at.query_params[k] = v
    return at.run()


def page(at) -> str:
    return " ".join(m.value for m in at.markdown)


def click(at, key):
    next(b for b in at.button if b.key == key).click().run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def buttons(at, prefix):
    return [b.key for b in at.button if b.key and b.key.startswith(prefix)]


# --- navigation -----------------------------------------------------------------------------

def test_dashboard_is_the_landing_page_with_real_counts():
    at = app()
    assert not at.exception
    html = page(at)
    statuses = [view.status_of(v) for v in VIEWS.values()]
    assert "Claims overview" in html
    assert f'<div class="v">{len(IDS)}</div>' in html
    assert f'<div class="v">{sum(s in ("covered", "not_covered") for s in statuses)}</div>' in html
    assert f'<div class="v">{sum(s == "fraud_review" for s in statuses)}</div>' in html
    assert sorted(buttons(at, "dash_CLM")) == sorted(f"dash_{i}" for i in IDS)


@pytest.mark.parametrize("key, marker", [("nav_claims", "Search and filter"), ("nav_new", "Process a claim file"),
                                         ("nav_workspace", "No claim selected"), ("nav_dashboard", "Claims overview")])
def test_top_navigation_switches_pages(key, marker):
    at = click(app(), key)
    assert marker in page(at)


def test_quick_actions_lead_to_new_claim_and_claims():
    assert "Process a claim file" in page(click(app(), "dash_new"))
    assert "Search and filter" in page(click(app(), "dash_all"))


def test_page_parameter_opens_a_page_directly():
    assert "Search and filter" in page(app(page="claims"))
    assert "No claim selected" in page(app(page="workspace"))


# --- claims list ------------------------------------------------------------------------------

def test_claims_list_shows_every_claim_with_its_status():
    at = app(page="claims")
    html = page(at)
    assert f"{len(IDS)} of {len(IDS)} claims" in html
    for cid, v in VIEWS.items():
        assert cid in html and view.STATUS_STYLES[v["status"]][0] in html


def test_search_filters_the_list():
    at = app(page="claims")
    at.text_input(key="claims_search").set_value("SYN-003").run()
    assert buttons(at, "list_") == ["list_CLM-SYN-003"] and "1 of 5 claims" in page(at)
    at.text_input(key="claims_search").set_value("nothing-matches").run()
    assert buttons(at, "list_") == [] and "No claim matches these filters" in page(at)


def test_status_filter():
    at = app(page="claims")
    at.multiselect(key="claims_status").select("Fraud review").run()
    expected = [f"list_{cid}" for cid, v in VIEWS.items() if v["status"] == "fraud_review"]
    assert buttons(at, "list_") == expected


def test_open_from_the_list_lands_in_the_workspace():
    at = click(app(page="claims"), "list_CLM-SYN-002")
    html = page(at)
    assert "CLM-SYN-002" in html and "Processing workflow" in html and len(at.tabs) == 6


# --- workspace, every claim -------------------------------------------------------------------------

@pytest.mark.parametrize("cid", IDS)
def test_workspace_shows_the_pipeline_decision(cid):
    at = app(page="workspace", claim=cid)
    v = VIEWS[cid]
    html = page(at)
    assert not at.exception and not at.error
    assert v["decision"]["decision_label"] in html and view.STATUS_STYLES[v["status"]][0] in html
    assert f"Fraud risk · {v['fraud']['risk_label']}" in html
    for stage in v["workflow"]:
        assert stage["label"] in html
    assert len(at.tabs) == 6
    labels = [e.label for e in at.expander]
    assert all(c["label"] in labels for c in v["decision"]["conclusions"])        # click-to-open sources
    assert any(e["evidence_id"] in " ".join(labels) for e in v["evidences"])
    assert "No damage-recognition model is used" in " ".join(i.value for i in at.info)
    assert "Technical details (original codes)" in labels


def test_claim_parameter_alone_opens_the_workspace():
    assert "Processing workflow" in page(app(claim="CLM-SYN-001"))


def test_technical_details_keep_the_original_codes():
    at = app(page="workspace", claim="CLM-SYN-002")
    codes = json.dumps([j.value for j in at.json])
    assert "no_repair_estimate" in codes and "needs_human_review" in codes
    assert "No repair estimate in the file" in page(at)                        # readable label shown first


@pytest.mark.parametrize("cid", [c for c, v in VIEWS.items() if v["fraud"]["risk"] == "unknown"])
def test_unknown_risk_is_explained(cid):
    infos = " ".join(i.value for i in app(page="workspace", claim=cid).info)
    assert "Unknown risk" in infos and "cannot say the risk is low" in infos


def test_inconsistencies_and_indicators_are_separate_sections():
    html = page(app(page="workspace", claim="CLM-SYN-004"))
    inc, ind = html.index("Document inconsistencies"), html.index("Suspicious indicators")
    assert "Estimate unrelated to the declared event" in html[inc:ind]


def test_unknown_claim_key_shows_the_empty_state():
    assert "No claim selected" in page(app(page="workspace", claim="CLM-NOPE"))


def test_back_to_all_claims():
    assert "Search and filter" in page(click(app(claim="CLM-SYN-001"), "ws_back"))


# --- new claim ----------------------------------------------------------------------------------

def test_upload_without_files_reports_an_error():
    at = click(app(page="new"), "upload_go")
    assert any("Choose at least a claim JSON" in e.value for e in at.error)


def test_folder_errors_are_reported():
    at = app(page="new")
    click(at, "folder_go")
    assert any("Enter a claim file" in e.value for e in at.error)
    at.text_input(key="folder_path").set_value("data/does-not-exist").run()
    click(at, "folder_go")
    assert any("claim file not found" in e.value for e in at.error)


def test_folder_claim_is_processed_listed_and_opened():
    at = app(page="new")
    at.text_input(key="folder_path").set_value(str(ROOT / "data" / "synthetic-dataset")).run()
    at.text_input(key="folder_claim_id").set_value("CLM-SYN-003").run()
    click(at, "folder_go")
    assert any("Processed CLM-SYN-003" in s.value for s in at.success)
    open_key = buttons(at, "open_")[0]
    html = page(click(at, open_key))
    assert "Processing workflow" in html and "Fraud review" in html
    click(at, "nav_claims")
    assert "6 of 6 claims" in page(at)                                 # the session claim joins the list


def test_claim_content_cannot_inject_html(tmp_path):
    kit = tmp_path / "kit"
    kit.mkdir()
    (kit / "claims.json").write_text(json.dumps([{"claim_id": "<b>INJECTED</b>", "policy_id": "X",
                                                  "incident": {"date": "2026-11-17", "type": "collision"}}]))
    at = app(page="new")
    at.text_input(key="folder_path").set_value(str(kit)).run()
    click(at, "folder_go")
    click(at, buttons(at, "open_")[0])
    html = page(at)
    assert "&lt;b&gt;INJECTED&lt;/b&gt;" in html and "<b>INJECTED</b>" not in html


def test_fraud_tab_of_clm_syn_003_separates_inconsistencies_from_indicators():
    """QA regression: the left column must not read as a finding when it is empty."""
    at = app(page="workspace", claim="CLM-SYN-003")
    assert not at.exception
    v = VIEWS["CLM-SYN-003"]
    html = page(at)
    assert v["inconsistencies"] == []
    assert ("No document inconsistency found. Contradictions about the claimed damage are listed under "
            "Suspicious indicators.") in html
    assert "The pieces disagree." not in html
    assert [s["name"] for s in v["indicators"]] == ["amount_mismatch", "document_predates_incident"]
    for s in v["indicators"]:
        assert view.SIGNAL_LABELS[s["name"]] in html and s["explanation"] in html
    assert v["fraud"]["score"] == 0.8 and v["fraud"]["risk"] == "high"
    assert '<div class="v">0.80</div>' in html and "Fraud risk · High" in html
    assert v["decision"]["decision"] == "undetermined" and v["decision"]["route"] == "fraud_review"
    assert v["status"] == "fraud_review"
