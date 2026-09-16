import datetime as dt
from pathlib import Path

import pytest

from form_filling_agent.extract import (
    RuleBasedTransformer, apply_transform, lookup_label, normalize_label, parse_labels, transform_document,
)
from form_filling_agent.schemas import FormSchema

ROOT = Path(__file__).resolve().parents[1]
W9 = FormSchema.from_yaml(ROOT / "schemas" / "w9.yaml")
W4 = FormSchema.from_yaml(ROOT / "schemas" / "w4.yaml")
IDENTITY_MD = (ROOT / "samples" / "user-identity.md").read_text(encoding="utf-8")


def test_normalize_label():
    assert normalize_label("  City, State & ZIP Code: ") == "city state and zip code"
    assert normalize_label("Social Security Number (SSN)") == "social security number ssn"


def test_parse_labels_handles_colon_lines_bold_bullets_tables_and_next_line_values():
    md = """# Heading is ignored
Full name: JANE DOE
- **Date of birth**: 01/02/1990
* Phone : (555) 010-0000
| Field | Value |
|---|---|
| Email | jane@example.com |
| Empty | N/A |
Street address:
77 Harbor Lane
Filing status
Married filing jointly
Full name: SHOULD NOT OVERRIDE
"""
    labels = parse_labels(md, known_labels=["filing status"])
    assert labels["full name"] == "JANE DOE"
    assert labels["date of birth"] == "01/02/1990"
    assert labels["phone"] == "(555) 010-0000"
    assert labels["email"] == "jane@example.com"
    assert "empty" not in labels                       # N/A is treated as missing
    assert labels["street address"] == "77 Harbor Lane"  # value on the following line
    assert labels["filing status"] == "Married filing jointly"  # known label, no colon
    assert "heading is ignored" not in labels


def test_lookup_label_prefers_exact_then_whole_word_containment():
    labels = {"social security number ssn": "123-45-6789", "state": "OH", "state id number": "X1"}
    assert lookup_label(labels, ["ssn"]) == "123-45-6789"
    assert lookup_label(labels, ["state"]) == "OH"
    assert lookup_label(labels, ["ss"]) is None  # 'ss' is not a whole word anywhere
    assert lookup_label(labels, ["missing", "social security number"]) == "123-45-6789"


@pytest.mark.parametrize("name,value,options,expected", [
    ("ssn_part", "123-45-6789", {"part": 1}, "123"),
    ("ssn_part", "123 45 6789", {"part": 2}, "45"),
    ("ssn_part", "123456789", {"part": 3}, "6789"),
    ("regex", "31-1234567", {"pattern": r"\d{2}-(\d{7})", "group": 1}, "1234567"),
    ("digits", "(937) 555-0142", {}, "9375550142"),
    ("first_word", "JOHN A SMITH", {}, "JOHN"),
    ("last_word", "JOHN A SMITH", {}, "SMITH"),
    ("all_but_last", "JOHN A SMITH", {}, "JOHN A"),
    ("all_but_last", "MADONNA", {}, "MADONNA"),
    ("before_comma", "SMITH, JOHN", {}, "SMITH"),
    ("after_comma", "SMITH, JOHN", {}, "JOHN"),
    ("multiply", "2", {"by": 2000}, "4000"),
    ("multiply", "$1,500.50", {"by": 2}, "3001"),  # integral products are written as integers
    ("multiply", "$1,500.25", {"by": 2}, "3000.50"),
    ("upper", "abc", {}, "ABC"),
])
def test_transforms(name, value, options, expected):
    assert apply_transform(name, value, **options) == expected


def test_transform_errors():
    with pytest.raises(ValueError):
        apply_transform("ssn_part", "12-34", part=1)
    with pytest.raises(ValueError):
        apply_transform("nope", "x")
    with pytest.raises(ValueError):
        apply_transform("multiply", "n/a", by=3)


def test_w9_transform_from_sample_document():
    data, trace = RuleBasedTransformer(today=dt.date(2026, 2, 6)).transform_with_report(IDENTITY_MD, W9)
    field_data = data.to_field_data()
    assert field_data["name"]["value"] == "JOHN A SMITH"
    assert field_data["address"]["value"] == "5480 MOUNTAIN RIDGE WAY"
    assert field_data["city_state_zip"]["value"] == "DAYTON, OH 45889"      # composed from City/State/ZIP
    assert (field_data["ssn_1"]["value"], field_data["ssn_2"]["value"], field_data["ssn_3"]["value"]) == ("123", "45", "6789")
    assert field_data["individual_sole_proprietor"]["value"] == "yes"
    assert field_data["date_signed"]["value"] == "02/06/2026"
    # unticked boxes and N/A values are omitted, not written as "no"
    for absent in ("c_corporation", "llc", "business_name", "exempt_payee_code", "ein_1", "ein_2"):
        assert absent not in field_data
    assert list(field_data) == [k for k in W9.keys if k in field_data]  # schema order preserved
    assert data.missing_required(W9) == []
    assert any(line.startswith("ssn_1: '123' via derive:ssn_part") for line in trace)
    assert any(line.startswith("c_corporation: left blank") for line in trace)
    # descriptions come from the schema, which is what the semantic matcher relies on
    assert field_data["ssn_2"]["description"] == W9.get("ssn_2").description


def test_w4_transform_derives_names_and_amounts():
    data = transform_document(IDENTITY_MD, W4, today=dt.date(2026, 2, 6))
    assert data.get("first_name") == "JOHN A"
    assert data.get("last_name") == "SMITH"
    assert data.get("ssn") == "123-45-6789"
    assert data.get("single_or_married_filing_separately") == "yes"
    assert "married_filing_jointly" not in data
    assert data.get("qualifying_children_amount") == "4000"
    assert data.get("other_dependents_amount") == "500"


def test_direct_sources_win_over_derive_and_defaults_apply_last():
    md = "First name: MARY\nLast name: JONES\nFull name: SOMEONE ELSE\nStreet address: 1 Main St\nCity: X\nState: NY\nZIP: 10001\nSSN: 111-22-3333\n"
    data = transform_document(md, W4, today=dt.date(2026, 1, 1))
    assert data.get("first_name") == "MARY" and data.get("last_name") == "JONES"
    assert data.get("date_signed") == "01/01/2026"


def test_pattern_fallback_and_missing_required():
    schema = FormSchema.from_dict({
        "form_type": "t",
        "fields": {
            "invoice": {"description": "Invoice number", "pattern": r"Invoice\s+#?([\w-]+)", "required": True},
            "total": {"description": "Total", "sources": ["total due"], "required": True},
        },
    })
    data = transform_document("Please pay Invoice #A-17 promptly.", schema)
    assert data.get("invoice") == "A-17"
    assert data.missing_required(schema) == ["total"]
