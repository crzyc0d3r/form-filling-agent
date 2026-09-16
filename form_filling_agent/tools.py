"""CrewAI tools for the agentic path (requires ``crewai``; import is guarded).

* :class:`DocumentScanTool` -- ``document_scanner``: file path -> markdown text
  (Datalab document conversion, or the local pypdf converter).
* :class:`FormFillTool` -- ``form_filler``: blank form + field data + output path ->
  completed PDF (Datalab form filling, or the local AcroForm filler).

The tools delegate to the same backend classes the offline pipeline uses, so the agents
and the deterministic path always produce identical artifacts for identical inputs.
"""
from __future__ import annotations

import json
from typing import Any, Dict, Type, Union

try:
    from crewai.tools import BaseTool
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover - depends on environment
    raise ImportError(
        "form_filling_agent.tools needs CrewAI: pip install -r requirements-real.txt"
    ) from exc

from .documents import get_converter
from .fillers import get_filler


class DocumentScanInput(BaseModel):
    file_path: str = Field(..., description="Path to identity document")


class DocumentScanTool(BaseTool):
    name: str = "document_scanner"
    description: str = "Scans identity document, extracts text."
    args_schema: Type[BaseModel] = DocumentScanInput
    backend: str = "auto"
    mode: str = "accurate"
    last_output: str = ""  # verbatim converter output of the latest call (the flow prefers it)

    def _run(self, file_path: str) -> str:
        kwargs = {"mode": self.mode} if self.backend == "datalab" else {}
        converter = get_converter(self.backend, **kwargs)
        self.last_output = converter.convert(file_path)
        return self.last_output


class FormFillInput(BaseModel):
    form_path: str = Field(..., description="Path to blank form PDF")
    field_data: Union[Dict[str, Any], str] = Field(
        ..., description="Field data to fill: {key: {'value': ..., 'description': ...}} (object or JSON string)"
    )
    output_path: str = Field(..., description="Path to save completed form")
    context: str = Field("", description="Context of form field matching")


class FormFillTool(BaseTool):
    name: str = "form_filler"
    description: str = "Fills PDF form with field data and completes form."
    args_schema: Type[BaseModel] = FormFillInput
    backend: str = "auto"
    confidence_threshold: float = 0.7
    last_summary: Dict[str, Any] = {}  # fields_filled / fields_not_found of the latest call

    def _run(self, form_path: str, field_data: Union[Dict[str, Any], str], output_path: str, context: str = "") -> str:
        if isinstance(field_data, str):
            field_data = json.loads(field_data)
        normalized: Dict[str, Dict[str, str]] = {}
        for key, item in dict(field_data).items():
            if isinstance(item, dict):
                normalized[key] = {"value": str(item.get("value", "")), "description": str(item.get("description", ""))}
            else:
                normalized[key] = {"value": str(item), "description": ""}
        filler = get_filler(self.backend, confidence_threshold=self.confidence_threshold)
        result = filler.fill(form_path, normalized, output_path, context=context)
        self.last_summary = {
            "output_path": result.output_path,
            "fields_filled": list(result.fields_filled),
            "fields_not_found": list(result.fields_not_found),
            "backend": result.backend,
        }
        return (
            f"Form filled with {filler.name}: {result.output_path}. "
            f"Fields filled: {result.fields_filled}. Fields not found: {result.fields_not_found}."
        )
