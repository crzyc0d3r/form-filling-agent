import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from form_filling_agent import run_form_filling, run_pipeline
from form_filling_agent.config import Settings
from form_filling_agent.documents import LocalConverter, get_converter
from form_filling_agent.fillers import read_field_values
from form_filling_agent.pipeline import (
    extract_document_data, fill_form, finalize, initialize, load_schema, transform_to_form_data,
)
from form_filling_agent.schemas import FlowState

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
SCHEMAS = ROOT / "schemas"


def test_local_converter_reads_pdf_and_markdown():
    converter = LocalConverter()
    from_pdf = converter.convert(str(SAMPLES / "user-identity.pdf"))
    from_md = converter.convert(str(SAMPLES / "user-identity.md"))
    for text in (from_pdf, from_md):
        assert "Full name: JOHN A SMITH" in text
        assert "Social Security Number: 123-45-6789" in text
    with pytest.raises(FileNotFoundError):
        converter.convert(str(SAMPLES / "nope.pdf"))
    with pytest.raises(ValueError):
        converter.convert(str(SAMPLES / "make_samples.py"))
    assert get_converter("auto").name == "local"


def test_pipeline_steps_advance_state(tmp_path):
    state = FlowState(
        document_file=str(SAMPLES / "user-identity.md"),
        blank_form_path=str(SAMPLES / "fw9-blank.pdf"),
        form_schema=load_schema(SCHEMAS / "w9.yaml"),
        output_path=str(tmp_path / "w9.pdf"),
    )
    events = []
    initialize(state, lambda s, m: events.append(s))
    assert state.status == "initialized"
    extract_document_data(state, LocalConverter(), lambda s, m: events.append(s))
    assert state.status == "data_extracted" and "JOHN A SMITH" in state.doc_data
    from form_filling_agent.extract import RuleBasedTransformer

    transform_to_form_data(state, RuleBasedTransformer(), lambda s, m: events.append(s))
    assert state.status == "form_ready" and state.form_data.get("ssn_3") == "6789"
    from form_filling_agent.fillers import LocalAcroFormFiller

    fill_form(state, LocalAcroFormFiller(), lambda s, m: events.append(s))
    assert state.status == "done" and Path(state.out).is_file()
    result = finalize(state)
    assert result["success"] and result["status"] == "completed"
    assert result["steps"] == ["initialized", "data_extracted", "form_ready", "done", "completed"]
    assert events[:4] == ["initialize", "extract_document_data", "extract_document_data", "transform_to_form_data"]


def test_initialize_validates_inputs(tmp_path, monkeypatch):
    schema = load_schema(SCHEMAS / "w9.yaml")
    with pytest.raises(FileNotFoundError):
        initialize(FlowState(document_file="missing.pdf", blank_form_path=str(SAMPLES / "fw9-blank.pdf"), form_schema=schema))
    with pytest.raises(FileNotFoundError):
        initialize(FlowState(document_file=str(SAMPLES / "user-identity.md"), blank_form_path="missing.pdf", form_schema=schema))
    with pytest.raises(ValueError):
        initialize(FlowState(document_file=str(SAMPLES / "user-identity.md"), blank_form_path=str(SAMPLES / "fw9-blank.pdf")))
    state = FlowState(document_file=str(SAMPLES / "user-identity.md"), blank_form_path=str(SAMPLES / "fw9-blank.pdf"), form_schema=schema)
    monkeypatch.chdir(tmp_path)
    initialize(state)
    assert state.output_path == str(Path("output") / "fw9-blank_completed.pdf")


def test_run_pipeline_end_to_end_w9_and_w4(tmp_path):
    w9 = run_pipeline(SAMPLES / "user-identity.pdf", SAMPLES / "fw9-blank.pdf", SCHEMAS / "w9.yaml", tmp_path / "w9.pdf", backend="local")
    assert w9["success"] and w9["backend"] == "local" and w9["form_type"] == "w9"
    assert w9["fields_not_found"] == []
    assert set(w9["fields_filled"]) == {"name", "individual_sole_proprietor", "address", "city_state_zip", "ssn_1", "ssn_2", "ssn_3", "date_signed"}
    values = read_field_values(str(tmp_path / "w9.pdf"))
    assert values["f1_01"] == "JOHN A SMITH" and values["f1_09"] == "123" and values["c1_1"] == "/Yes"
    assert "document_markdown" in w9

    w4 = run_pipeline(SAMPLES / "user-identity.md", SAMPLES / "fw4-blank.pdf", SCHEMAS / "w4.yaml", tmp_path / "w4.pdf", backend="local")
    assert w4["success"] and w4["fields_not_found"] == []
    values = read_field_values(str(tmp_path / "w4.pdf"))
    assert values["f1_01"] == "JOHN A" and values["f1_02"] == "SMITH" and values["f1_05"] == "123-45-6789"
    assert values["c1_1"] == "/Yes" and values["c1_2"] == "/Off"
    assert values["f1_09"] == "4000" and values["f1_10"] == "500"


def test_required_field_missing_raises(tmp_path):
    (tmp_path / "doc.md").write_text("Phone: 555\n", encoding="utf-8")
    with pytest.raises(ValueError, match="required fields"):
        run_pipeline(tmp_path / "doc.md", SAMPLES / "fw9-blank.pdf", SCHEMAS / "w9.yaml", tmp_path / "x.pdf", backend="local")


def test_run_form_filling_auto_mode_falls_back_to_offline(tmp_path):
    settings = Settings.from_env(dotenv=None)
    mode, reason = settings.resolve_mode("auto")
    assert mode == "offline"
    result = run_form_filling(SAMPLES / "user-identity.md", SAMPLES / "fw9-blank.pdf", SCHEMAS / "w9.yaml", tmp_path / "o.pdf",
                              mode="auto", backend="auto", settings=settings)
    assert result["mode"] == "offline" and result["success"]
    assert result["mode_reason"] == reason
    if not settings.crewai_installed:
        with pytest.raises(RuntimeError):
            settings.resolve_mode("crewai")


def test_settings_llm_kwargs_and_backend_resolution(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    monkeypatch.setenv("FORM_AGENT_MODEL", "openrouter/minimax/minimax-m2.1")
    settings = Settings.from_env(dotenv=None)
    assert settings.llm_kwargs() == {"model": "openrouter/minimax/minimax-m2.1", "api_key": "sk-test"}
    assert settings.llm_key_available
    assert settings.resolve_backend("auto")[0] == "local"
    with pytest.raises(RuntimeError):
        settings.resolve_backend("datalab")
    monkeypatch.setenv("FORM_AGENT_MODEL", "ollama/llama3.1")
    assert Settings.from_env(dotenv=None).llm_key_available
    monkeypatch.delenv("OPENROUTER_API_KEY")
    monkeypatch.setenv("FORM_AGENT_MODEL", "openrouter/minimax/minimax-m2.1")
    assert not Settings.from_env(dotenv=None).llm_key_available


def _cli(*args):
    return subprocess.run([sys.executable, "-m", "form_filling_agent", *args], cwd=ROOT, capture_output=True, text=True)


def test_cli_end_to_end(tmp_path):
    out = tmp_path / "cli.pdf"
    proc = _cli("-d", "samples/user-identity.pdf", "-f", "samples/fw9-blank.pdf", "-s", "schemas/w9.yaml",
                "-o", str(out), "--offline", "--show-values", "--json", str(tmp_path / "r.json"))
    assert proc.returncode == 0, proc.stderr
    assert "status:     completed" in proc.stdout and "f1_01" in proc.stdout
    payload = json.loads((tmp_path / "r.json").read_text())
    assert payload["fields_filled"][0] == "name" and "document_markdown" not in payload
    assert out.is_file()


def test_cli_list_fields_and_extract_only():
    proc = _cli("--list-fields", "samples/fw4-blank.pdf")
    assert proc.returncode == 0 and "f1_05" in proc.stdout and "Step 1(b)" in proc.stdout
    proc = _cli("--extract-only", "-d", "samples/user-identity.md", "-s", "schemas/w4.yaml", "--offline", "-q")
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["last_name"]["value"] == "SMITH"
    proc = _cli("-d", "samples/user-identity.md", "-s", "schemas/w9.yaml")
    assert proc.returncode != 0 and "--form" in proc.stderr
