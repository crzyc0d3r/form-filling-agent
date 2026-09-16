import json
from pathlib import Path

import pytest

from form_filling_agent.schemas import FieldSpec, FieldValue, FlowState, FormData, FormSchema

ROOT = Path(__file__).resolve().parents[1]


def test_w9_schema_loads_and_describes_fields():
    schema = FormSchema.from_yaml(ROOT / "schemas" / "w9.yaml")
    assert schema.form_type == "w9"
    assert "name" in schema.keys and "ssn_3" in schema.keys
    assert schema.get("name").required is True
    assert schema.get("individual_sole_proprietor").kind == "checkbox"
    assert schema.get("ssn_1").derive["transform"] == "ssn_part"
    instructions = schema.field_instructions()
    assert instructions.startswith("- name: Name of entity/individual (Line 1)")
    assert instructions.count("\n") == len(schema.fields) - 1
    assert schema.required_keys() == ["name", "address", "city_state_zip"]


def test_w4_schema_loads():
    schema = FormSchema.from_yaml(ROOT / "schemas" / "w4.yaml")
    assert schema.form_type == "w4"
    assert schema.get("first_name").derive["transform"] == "all_but_last"


def test_schema_from_dict_list_form_and_json_round_trip():
    schema = FormSchema.from_dict({
        "form_type": "demo",
        "title": "Demo",
        "fields": [{"key": "a", "description": "Field A", "required": True}, {"key": "b", "description": "Field B"}],
    })
    assert schema.keys == ["a", "b"]
    again = FormSchema.from_text(json.dumps(schema.to_dict()), suffix=".json")
    assert again.keys == ["a", "b"] and again.get("a").required is True


@pytest.mark.parametrize("bad", [
    {"form_type": "x", "fields": {}},
    {"form_type": "x", "fields": {"ok": {"description": "d"}, "bad key": {"description": "d"}}},
    {"form_type": "x", "fields": {"a": {"description": "d", "kind": "radio"}}},
    {"form_type": "x", "fields": {"a": {"description": "d", "unknown_option": 1}}},
    {"form_type": "x", "fields": {"a": {}}},
])
def test_invalid_schemas_are_rejected(bad):
    with pytest.raises(ValueError):
        FormSchema.from_dict(bad)


def test_duplicate_keys_rejected():
    with pytest.raises(ValueError):
        FormSchema(form_type="x", title="x", fields=[FieldSpec("a", "d"), FieldSpec("a", "d")])


def test_form_data_from_field_data_variants():
    schema = FormSchema.from_yaml(ROOT / "schemas" / "w9.yaml")
    raw = {
        "name": {"value": " JOHN ", "description": "Name"},
        "address": "5480 MOUNTAIN RIDGE WAY",         # bare value -> description back-filled
        "ssn_1": {"value": "", "description": "x"},    # empty -> dropped
        "unknown": {"value": "zzz", "description": ""},  # not in schema -> dropped
        "ein_1": None,
    }
    data = FormData.from_field_data(raw, schema)
    assert data.get("name") == "JOHN"
    assert data.fields["address"].description == schema.get("address").description
    assert "ssn_1" not in data and "unknown" not in data and "ein_1" not in data
    assert data.missing_required(schema) == ["city_state_zip"]
    wrapped = FormData.from_field_data({"form_data": raw}, schema)
    assert wrapped.to_field_data() == data.to_field_data()
    assert json.loads(data.to_json())["name"]["value"] == "JOHN"


def test_flow_state_result_shape():
    schema = FormSchema.from_dict({"form_type": "demo", "fields": {"a": {"description": "A"}}})
    state = FlowState(form_schema=schema, form_data=FormData({"a": FieldValue("1", "A")}))
    state.mark("done")
    state.mark("completed")
    result = state.result()
    assert result["success"] is True
    assert result["form_type"] == "demo"
    assert result["form_data"] == {"a": {"value": "1", "description": "A"}}
    assert result["steps"] == ["done", "completed"]


def test_pydantic_model_builder_validates_llm_output():
    pytest.importorskip("pydantic")
    from form_filling_agent.schemas import build_pydantic_form_model, form_data_from_model

    schema = FormSchema.from_yaml(ROOT / "schemas" / "w9.yaml")
    model = build_pydantic_form_model(schema)
    instance = model.model_validate({
        "name": {"value": "JOHN A SMITH", "description": "Line 1"},
        "address": {"value": "5480 MOUNTAIN RIDGE WAY", "description": "Line 5"},
        "city_state_zip": {"value": "DAYTON, OH 45889", "description": "Line 6"},
    })
    data = form_data_from_model(instance, schema)
    assert data.get("name") == "JOHN A SMITH" and len(data) == 3
    with pytest.raises(Exception):
        model.model_validate({"address": {"value": "x", "description": "y"}})  # required 'name' missing
