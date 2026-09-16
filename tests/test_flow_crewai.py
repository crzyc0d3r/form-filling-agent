"""CrewAI flow tests -- skipped unless CrewAI is installed.

Structure checks run without any API key. The end-to-end run needs a real model and is
opt-in: ``FORM_AGENT_E2E=1 OPENROUTER_API_KEY=... pytest tests/test_flow_crewai.py``.
"""
import os
from pathlib import Path

import pytest

crewai = pytest.importorskip("crewai")

from form_filling_agent.config import Settings  # noqa: E402
from form_filling_agent.flow import FormFillingFlow, FormFillingFlowState, run_flow  # noqa: E402
from form_filling_agent.tools import DocumentScanTool, FormFillTool  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"


def _settings() -> Settings:
    return Settings(model="openrouter/minimax/minimax-m2.1", openrouter_api_key="sk-test", backend="local", mode="crewai")


def test_tools_run_local_backends(tmp_path):
    scan = DocumentScanTool(backend="local")
    text = scan._run(str(SAMPLES / "user-identity.md"))
    assert "JOHN A SMITH" in text and scan.last_output == text
    fill = FormFillTool(backend="local")
    message = fill._run(
        str(SAMPLES / "fw9-blank.pdf"),
        '{"name": {"value": "JOHN A SMITH", "description": "Name of entity/individual (Line 1)"}}',
        str(tmp_path / "filled.pdf"),
        "W-9",
    )
    assert "Fields filled: ['name']" in message and (tmp_path / "filled.pdf").is_file()
    assert fill.last_summary["fields_filled"] == ["name"]


def test_flow_builds_agents_tasks_and_listeners():
    flow = FormFillingFlow(settings=_settings(), backend="local", schema=ROOT / "schemas" / "w9.yaml")
    assert flow.backend_name == "local"
    assert flow.scanner_agent.role == "Document Scanner Specialist"
    assert flow.filler_agent.tools[0].name == "form_filler"
    assert flow.scanner_agent.tools[0].name == "document_scanner"
    task = flow._transform_task(flow.schema)
    assert task.output_pydantic is not None
    assert "name" in task.output_pydantic.model_fields
    inputs = flow._inputs(document="x.pdf")
    assert inputs["document"] == "x.pdf" and inputs["form_name"].startswith("W-9")
    assert "- ssn_1:" in inputs["field_instructions"]
    # every step is wired to the previous one
    listeners = getattr(flow, "_listeners", {}) or {}
    assert {"extract_document_data", "transform_to_form_data", "fill_form", "finalize"} <= set(listeners)
    state = FormFillingFlowState()
    assert state.status == "pending" and state.form_data == {}


@pytest.mark.skipif(not os.environ.get("FORM_AGENT_E2E"), reason="set FORM_AGENT_E2E=1 (and an LLM key) to run the agents")
def test_flow_end_to_end(tmp_path):
    settings = Settings.from_env()
    result = run_flow(SAMPLES / "user-identity.pdf", SAMPLES / "fw9-blank.pdf", ROOT / "schemas" / "w9.yaml",
                      tmp_path / "w9.pdf", settings=settings, backend="local")
    assert result["success"] and Path(result["output_path"]).is_file()
    assert result["form_data"]["name"]["value"].upper().startswith("JOHN")
