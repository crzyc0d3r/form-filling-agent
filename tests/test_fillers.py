from pathlib import Path

import pytest

from form_filling_agent.fillers import (
    LocalAcroFormFiller, PdfField, assign_fields, get_filler, inspect_fields, match_score, read_field_values,
)

ROOT = Path(__file__).resolve().parents[1]
W9_FORM = ROOT / "samples" / "fw9-blank.pdf"
W4_FORM = ROOT / "samples" / "fw4-blank.pdf"


def test_inspect_fields_reads_names_types_tooltips_and_states():
    fields = {f.name: f for f in inspect_fields(str(W9_FORM))}
    assert fields["f1_01"].field_type == "text"
    assert fields["f1_01"].tooltip.startswith("Line 1. Name of entity/individual")
    assert fields["c1_1"].field_type == "checkbox"
    assert fields["c1_1"].on_state == "/Yes"
    assert PdfField("topmostSubform[0].Page1[0].f1_01[0]", "text").short_name == "f1_01"


def test_match_score_prefers_the_right_tooltip():
    fields = {f.name: f for f in inspect_fields(str(W9_FORM))}
    name_desc = "Name of entity/individual (Line 1)"
    assert match_score("name", name_desc, fields["f1_01"]) > match_score("name", name_desc, fields["f1_02"])
    # 0.6*containment + 0.4*jaccard: containment is perfect here, but the opaque
    # field name ("f1", "01") always enters the Jaccard union, so ~0.886 is the
    # ceiling for any non-identical name.
    assert match_score("name", name_desc, fields["f1_01"]) >= 0.85
    ssn_desc = "Social security number, middle 2 digits (Part I - box 1)"
    scores = {n: match_score("ssn_2", ssn_desc, fields[n]) for n in ("f1_09", "f1_10", "f1_11")}
    assert max(scores, key=scores.get) == "f1_10"
    # exact key == field name is a perfect match regardless of description
    assert match_score("f1_07", "whatever", fields["f1_07"]) == 1.0
    assert match_score("zzz", "nothing in common", fields["f1_07"]) == 0.0


def test_assign_fields_is_one_to_one_and_respects_threshold():
    fields = inspect_fields(str(W9_FORM))
    data = {
        "ssn_1": {"value": "123", "description": "Social security number, first 3 digits (Part I - box 1)"},
        "ssn_2": {"value": "45", "description": "Social security number, middle 2 digits (Part I - box 1)"},
        "ssn_3": {"value": "6789", "description": "Social security number, last 4 digits (Part I - box 1)"},
        "individual_sole_proprietor": {"value": "yes", "description": "Federal tax classification: Individual/sole proprietor (Line 3a checkbox)"},
        "favourite_colour": {"value": "blue", "description": "Favourite colour"},
    }
    assigned = assign_fields(data, fields, confidence_threshold=0.5)
    assert {k: v[0].name for k, v in assigned.items()} == {
        "ssn_1": "f1_09", "ssn_2": "f1_10", "ssn_3": "f1_11", "individual_sole_proprietor": "c1_1",
    }
    # Raising the threshold drops the weakest matches first: ssn_3 (its tooltip
    # shares fewer tokens with "last 4 digits") and the unmatched favourite_colour.
    strict = assign_fields(data, fields, confidence_threshold=0.8)
    assert set(strict) == {"ssn_1", "ssn_2", "individual_sole_proprietor"}
    assert assign_fields(data, fields, confidence_threshold=0.99) == {}


def test_local_filler_writes_values_and_ticks_checkbox(tmp_path):
    filler = LocalAcroFormFiller()
    data = {
        "name": {"value": "JOHN A SMITH", "description": "Name of entity/individual (Line 1)"},
        "address": {"value": "5480 MOUNTAIN RIDGE WAY", "description": "Address (number, street, and apt. or suite no.) (Line 5)"},
        "city_state_zip": {"value": "DAYTON, OH 45889", "description": "City, state, and ZIP code (Line 6)"},
        "llc": {"value": "yes", "description": "Federal tax classification: LLC (Line 3a checkbox)"},
        "c_corporation": {"value": "no", "description": "Federal tax classification: C corporation (Line 3a checkbox)"},
        "date_signed": {"value": "02/06/2026", "description": "Date signed (Part II - Certification)"},
        "shoe_size": {"value": "42", "description": "Shoe size"},
    }
    out = tmp_path / "out" / "filled.pdf"
    result = filler.fill(str(W9_FORM), data, str(out), context="W-9")
    assert out.is_file() and result.backend == "local"
    assert result.fields_not_found == ["shoe_size"]
    assert set(result.fields_filled) == {"name", "address", "city_state_zip", "llc", "c_corporation", "date_signed"}
    values = read_field_values(str(out))
    assert values["f1_01"] == "JOHN A SMITH"
    assert values["f1_06"] == "5480 MOUNTAIN RIDGE WAY"
    assert values["f1_07"] == "DAYTON, OH 45889"
    assert values["f1_15"] == "02/06/2026"
    assert values["c1_6"] == "/Yes"
    assert values["c1_2"] == "/Off"
    assert values["f1_02"] == ""  # untouched
    assert result.matches["name"]["pdf_field"] == "f1_01" and result.matches["name"]["score"] >= 0.85
    assert "shoe_size" not in result.matches


def test_local_filler_rejects_pdfs_without_fields(tmp_path):
    from pypdf import PdfWriter

    flat = tmp_path / "flat.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with flat.open("wb") as handle:
        writer.write(handle)
    with pytest.raises(ValueError, match="no fillable"):
        LocalAcroFormFiller().fill(str(flat), {"a": {"value": "1", "description": "A"}}, str(tmp_path / "x.pdf"))
    with pytest.raises(FileNotFoundError):
        LocalAcroFormFiller().fill(str(tmp_path / "missing.pdf"), {}, str(tmp_path / "y.pdf"))


def test_get_filler_backends():
    assert isinstance(get_filler("auto"), LocalAcroFormFiller)  # no DATALAB_API_KEY in tests
    assert isinstance(get_filler("local", confidence_threshold=0.3), LocalAcroFormFiller)
    with pytest.raises(RuntimeError):
        get_filler("datalab")
    with pytest.raises(ValueError):
        get_filler("cloud")


def test_w4_form_fields_present():
    names = {f.name for f in inspect_fields(str(W4_FORM))}
    assert {"f1_01", "f1_02", "f1_05", "c1_1", "c1_2", "c1_3", "f1_09", "f1_15"} <= names
