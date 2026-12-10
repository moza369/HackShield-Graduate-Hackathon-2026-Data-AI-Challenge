"""EvidenceStore models: contract conformance and structured rejection."""

import jsonschema
import pytest
from pydantic import ValidationError

from vericlaim.errors import EvidenceStoreError, IssueCode
from vericlaim.schemas import (
    Evidence,
    EvidenceStore,
    SourceType,
    parse_store,
    parse_store_or_raise,
)


def codes(issues):
    return [i.code for i in issues]


# --- valid stores -----------------------------------------------------------

def test_official_sample_store_is_accepted(sample_store_data):
    store, issues = parse_store(sample_store_data)
    assert issues == []
    assert store.claim_id == "CLM-DEMO-001"
    assert len(store.evidences) == 6
    assert store.get("ev-pdf-estimate-amount").attributes["amount_eur"] == 1850


def test_dump_validates_against_official_json_schema(sample_store_data, official_schema):
    store = parse_store_or_raise(sample_store_data)
    jsonschema.Draft202012Validator(official_schema).validate(store.model_dump(mode="json"))


def test_structured_signal_details_stay_contract_compatible(sample_store_data, official_schema):
    sample_store_data["fraud"]["details"] = [{
        "name": "amount_mismatch", "weight": 0.5, "explanation": "declared vs estimate",
        "evidence_ids": ["ev-pdf-estimate-amount", "ev-form-incident-date"],
    }]
    store = parse_store_or_raise(sample_store_data)
    jsonschema.Draft202012Validator(official_schema).validate(store.model_dump(mode="json"))


def test_read_helpers(sample_store_data):
    store = parse_store_or_raise(sample_store_data)
    assert "ev-form-incident-date" in store.ids()
    assert store.get("ev-does-not-exist") is None
    assert len(store.by_source("image")) == 3
    assert len(store.by_source(SourceType.CONTRACT)) == 1


def test_evidence_is_immutable(sample_store_data):
    store = parse_store_or_raise(sample_store_data)
    with pytest.raises(ValidationError):
        store.evidences[0].confidence = 0.1


# --- duplicate ids --------------------------------------------------------------

def test_duplicate_evidence_id_rejected(sample_store_data):
    sample_store_data["evidences"].append(dict(sample_store_data["evidences"][0]))
    store, issues = parse_store(sample_store_data)
    assert store is None
    assert codes(issues) == [IssueCode.DUPLICATE_EVIDENCE_ID]
    assert issues[0].evidence_id == "ev-form-incident-date"


def test_duplicate_reported_even_when_another_field_is_invalid(sample_store_data):
    sample_store_data["evidences"].append(dict(sample_store_data["evidences"][0]))
    sample_store_data["evidences"][1]["confidence"] = 2.0
    _, issues = parse_store(sample_store_data)
    assert set(codes(issues)) == {IssueCode.DUPLICATE_EVIDENCE_ID, IssueCode.CONFIDENCE_OUT_OF_RANGE}


def test_direct_construction_also_rejects_duplicates(sample_store_data):
    sample_store_data["evidences"].append(dict(sample_store_data["evidences"][0]))
    with pytest.raises(ValidationError, match="duplicate evidence ids"):
        EvidenceStore.model_validate(sample_store_data)


# --- id format, source, confidence, text --------------------------------------------

@pytest.mark.parametrize("bad_id", ["EV-form-date", "form-date", "ev_form_date", "ev-", "ev-Form", ""])
def test_malformed_evidence_id_rejected(sample_store_data, bad_id):
    sample_store_data["evidences"][0]["evidence_id"] = bad_id
    _, issues = parse_store(sample_store_data)
    assert codes(issues) == [IssueCode.INVALID_EVIDENCE_ID]
    assert issues[0].field == "evidences[0].evidence_id"
    assert issues[0].evidence_id == bad_id


def test_unknown_source_type_rejected(sample_store_data):
    sample_store_data["evidences"][2]["source_type"] = "video"
    _, issues = parse_store(sample_store_data)
    assert codes(issues) == [IssueCode.INVALID_SOURCE_TYPE]
    assert issues[0].evidence_id == "ev-image-left-side-damage"


@pytest.mark.parametrize("bad", [1.01, -0.01, float("nan"), float("inf")])
def test_confidence_out_of_range_rejected(sample_store_data, bad):
    sample_store_data["evidences"][0]["confidence"] = bad
    _, issues = parse_store(sample_store_data)
    assert codes(issues) == [IssueCode.CONFIDENCE_OUT_OF_RANGE]


def test_blank_claim_text_rejected(sample_store_data):
    sample_store_data["evidences"][0]["claim"] = "   "
    _, issues = parse_store(sample_store_data)
    assert codes(issues) == [IssueCode.EMPTY_CLAIM_TEXT]


def test_unexpected_evidence_field_rejected(sample_store_data):
    sample_store_data["evidences"][0]["raw_file_bytes"] = "..."
    _, issues = parse_store(sample_store_data)
    assert codes(issues) == [IssueCode.INVALID_EVIDENCE]


def test_missing_required_evidence_field_rejected(sample_store_data):
    del sample_store_data["evidences"][0]["claim"]
    _, issues = parse_store(sample_store_data)
    assert codes(issues) == [IssueCode.INVALID_EVIDENCE]
    assert issues[0].field == "evidences[0].claim"


# --- store level --------------------------------------------------------------------

def test_wrong_domain_rejected(sample_store_data):
    sample_store_data["domain"] = "home"
    _, issues = parse_store(sample_store_data)
    assert codes(issues) == [IssueCode.INVALID_STORE]
    assert issues[0].field == "domain"


def test_missing_fraud_block_rejected(sample_store_data):
    del sample_store_data["fraud"]
    _, issues = parse_store(sample_store_data)
    assert codes(issues) == [IssueCode.INVALID_STORE]


def test_signal_citing_unknown_evidence_rejected(sample_store_data):
    sample_store_data["consistency"]["details"] = [{
        "name": "date_contradiction", "explanation": "estimate before incident",
        "evidence_ids": ["ev-form-incident-date", "ev-pdf-fabricated-date"],
    }]
    _, issues = parse_store(sample_store_data)
    assert codes(issues) == [IssueCode.UNKNOWN_SIGNAL_EVIDENCE]
    assert issues[0].evidence_id == "ev-pdf-fabricated-date"


def test_parse_store_or_raise_carries_structured_issues(sample_store_data):
    sample_store_data["evidences"][0]["confidence"] = 3
    with pytest.raises(EvidenceStoreError) as exc:
        parse_store_or_raise(sample_store_data)
    assert codes(exc.value.issues) == [IssueCode.CONFIDENCE_OUT_OF_RANGE]


def test_evidence_model_used_directly():
    e = Evidence(evidence_id="ev-form-incident-type", source_type="form",
                 claim="Declared type: collision.", confidence=1, attributes={"incident_type": "collision"})
    assert e.source_type is SourceType.FORM
