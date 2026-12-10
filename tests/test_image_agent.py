"""Image agent: format, dimensions and quality; never a damage judgement."""

import pytest

from conftest import ROOT, make_png
from vericlaim.agents.image_agent import analyse
from vericlaim.attachments import check_attachment
from vericlaim.citations import Conclusion, check_support
from vericlaim.errors import IssueCode
from vericlaim.ingest import Attachment
from vericlaim.schemas import Consistency, EvidenceStore, Fraud


def evidence_for(path):
    att = Attachment(declared_path=path.name, kind="image", path=path, pointer="/0/attachments/0")
    chk = check_attachment(att)
    assert chk.status == "ok", chk.detail
    return analyse(chk, "ev-image-test")


def test_usable_photo_is_recorded_as_not_analysed(tmp_path):
    e = evidence_for(make_png(tmp_path / "photo.png", size=(640, 480)))
    a = e.attributes
    assert (a["image_format"], a["width"], a["height"]) == ("PNG", 640, 480)
    assert a["quality_status"] == "ok" and a["visual_status"] == "not_analysed"
    assert a["damage_assessment"] == "not_performed"
    assert "damage_present" not in a and "severity" not in a
    assert "error_state" not in a
    assert "ne confirme ni n'infirme" in e.claim


@pytest.mark.parametrize("size, color, status", [
    ((120, 90), (180, 40, 40), "too_small"),
    ((640, 480), (3, 3, 3), "too_dark"),
    ((640, 480), (252, 252, 252), "overexposed"),
    ((640, 480), (120, 120, 120), "low_detail"),
])
def test_quality_failures_are_low_quality(tmp_path, size, color, status):
    from PIL import Image
    path = tmp_path / "p.png"
    Image.new("RGB", size, color).save(path)
    e = evidence_for(path)
    assert e.attributes["quality_status"] == status
    assert e.attributes["visual_status"] == "unusable"
    assert e.attributes["error_state"] == "low_quality"


def test_jpeg_is_measured_too(tmp_path):
    from PIL import Image
    path = tmp_path / "p.jpg"
    make_png(tmp_path / "src.png", size=(800, 600))
    Image.open(tmp_path / "src.png").convert("RGB").save(path, format="JPEG")
    assert evidence_for(path).attributes["image_format"] == "JPEG"


def test_svg_dimensions_are_read_and_its_text_is_ignored(tmp_path):
    path = tmp_path / "dessin.svg"
    path.write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 700">'
                    '<title>Dommage important portiere</title><rect width="10" height="10"/></svg>')
    e = evidence_for(path)
    a = e.attributes
    assert (a["image_format"], a["width"], a["height"]) == ("SVG", 1200, 700)
    assert a["quality_status"] == "not_measured_vector" and a["visual_status"] == "not_analysed"
    assert "Dommage" not in e.claim and "Dommage" not in str(a)


def test_official_svgs_are_not_analysed():
    for name in ["damage-left-side.svg", "damage-front-bumper.svg", "damage-rear-view.svg"]:
        e = evidence_for(ROOT / "data" / "sample-claim" / name)
        assert e.attributes["visual_status"] == "not_analysed"


def test_an_unanalysed_image_cannot_support_a_damage_conclusion(tmp_path):
    e = evidence_for(make_png(tmp_path / "photo.png", size=(640, 480)))
    store = EvidenceStore(claim_id="X", domain="auto", evidences=[e],
                          fraud=Fraud.not_assessed(), consistency=Consistency.not_assessed())
    issues = check_support(Conclusion(kind="image_damage", citations=["ev-image-test"]), store)
    assert [i.code for i in issues] == [IssueCode.MISSING_SUPPORT]
