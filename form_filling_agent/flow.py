"""The agentic path: a CrewAI ``Flow`` with three agents and two tools.

    initialize -> extract_document_data -> transform_to_form_data -> fill_form -> finalize

* **Document Scanner Specialist** (``document_scanner`` tool) converts the source document
  to markdown.
* **Form Data Transformer** structures that text into ``{key: {value, description}}`` for
  the selected schema; its answer is validated with a pydantic model built from the schema.
* **Form Filler** (``form_filler`` tool) writes the completed PDF.

Each step listens to the previous one and passes ``self.state`` forward. Every step has a
deterministic safety net (the same backends the offline pipeline uses), so a flaky model
answer degrades to rule-based behaviour instead of a crash; ``result["fallbacks"]`` says
when that happened. Requires ``crewai`` (``pip install -r requirements-real.txt``).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

try:
    from crewai import LLM, Agent, Crew, Process, Task
    from crewai.flow.flow import Flow, listen, start
    from pydantic import BaseModel
except ImportError as exc:  # pragma: no cover - depends on environment
    raise ImportError("form_filling_agent.flow needs CrewAI: pip install -r requirements-real.txt") from exc

from .agents import FILL_TASK, FILLER, SCAN_TASK, SCANNER, TRANSFORM_TASK, TRANSFORMER, prompt_inputs
from .config import Settings
from .documents import get_converter
from .extract import RuleBasedTransformer
from .fillers import get_filler
from .pipeline import load_schema
from .schemas import FormData, FormSchema, build_pydantic_form_model, form_data_from_model
from .tools import DocumentScanTool, FormFillTool


class FormFillingFlowState(BaseModel):
    document_file: str = ""
    blank_form_path: str = ""
    form_schema_path: str = ""
    output_path: str = ""
    status: str = "pending"
    doc_data: str = ""
    form_data: Dict[str, Dict[str, str]] = {}
    out: str = ""
    fields_filled: List[str] = []
    fields_not_found: List[str] = []
    fallbacks: List[str] = []


def _strip_fences(text: str) -> str:
    text = text.strip()
    match = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    return match.group(1).strip() if match else text


class FormFillingFlow(Flow[FormFillingFlowState]):
    """Three agents, two tools, one shared state."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        backend: Optional[str] = None,
        schema: Union[None, str, Path, FormSchema, Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.settings = settings or Settings.from_env()
        self.backend_name, self.backend_reason = self.settings.resolve_backend(backend)
        self.llm = LLM(**self.settings.llm_kwargs())
        self.schema: Optional[FormSchema] = load_schema(schema) if schema is not None else None
        self.scan_tool = DocumentScanTool(backend=self.backend_name)
        self.fill_tool = FormFillTool(backend=self.backend_name, confidence_threshold=self.settings.confidence_threshold)
        self._build_agents()

    # -- agents & tasks ------------------------------------------------------------
    def _build_agents(self) -> None:
        verbose = self.settings.verbose
        self.scanner_agent = Agent(
            role=SCANNER.role, goal=SCANNER.goal, backstory=SCANNER.backstory,
            tools=[self.scan_tool], llm=self.llm, verbose=verbose,
        )
        self.scan_task = Task(
            description=SCAN_TASK.description, expected_output=SCAN_TASK.expected_output, agent=self.scanner_agent,
        )
        self.transformer_agent = Agent(
            role=TRANSFORMER.role, goal=TRANSFORMER.goal, backstory=TRANSFORMER.backstory,
            llm=self.llm, verbose=verbose,
        )
        self.filler_agent = Agent(
            role=FILLER.role, goal=FILLER.goal, backstory=FILLER.backstory,
            tools=[self.fill_tool], llm=self.llm, verbose=verbose,
        )
        self.fill_task = Task(
            description=FILL_TASK.description, expected_output=FILL_TASK.expected_output, agent=self.filler_agent,
        )

    def _transform_task(self, schema: FormSchema) -> Task:
        """Built per run: the pydantic output model depends on the schema."""
        return Task(
            description=TRANSFORM_TASK.description,
            expected_output=TRANSFORM_TASK.expected_output,
            agent=self.transformer_agent,
            output_pydantic=build_pydantic_form_model(schema),
        )

    def _inputs(self, **extra: str) -> Dict[str, str]:
        assert self.schema is not None
        base = {"document": "", "extracted_text": "", "form": "", "data": "", "output": ""}
        base.update(prompt_inputs(self.schema))
        base.update({k: str(v) for k, v in extra.items()})
        return base

    def _run(self, agent: Agent, task: Task, **inputs: str):
        crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=self.settings.verbose)
        return crew.kickoff(inputs=self._inputs(**inputs))

    # -- steps ---------------------------------------------------------------------
    @start()
    def initialize(self) -> str:
        if self.schema is None:
            if not self.state.form_schema_path:
                raise ValueError("set state.form_schema_path or pass schema= to the flow")
            self.schema = load_schema(self.state.form_schema_path)
        for label, path in (("document", self.state.document_file), ("blank form", self.state.blank_form_path)):
            if not path or not Path(path).is_file():
                raise FileNotFoundError(f"{label} not found: {path!r}")
        if not self.state.output_path:
            self.state.output_path = str(Path("output") / f"{Path(self.state.blank_form_path).stem}_completed.pdf")
        Path(self.state.output_path).parent.mkdir(parents=True, exist_ok=True)
        self.state.status = "initialized"
        return self.state.status

    @listen(initialize)
    def extract_document_data(self, prev: str) -> str:
        res = self._run(self.scanner_agent, self.scan_task, document=self.state.document_file)
        # Prefer the tool's verbatim markdown over the agent's paraphrase when available.
        text = self.scan_tool.last_output or (res.raw if hasattr(res, "raw") else str(res))
        if not str(text).strip():
            self.state.fallbacks.append("extract_document_data: agent returned nothing, ran the converter directly")
            text = get_converter(self.backend_name).convert(self.state.document_file)
        self.state.doc_data = str(text)
        self.state.status = "data_extracted"
        return self.state.status

    @listen(extract_document_data)
    def transform_to_form_data(self, prev: str) -> str:
        assert self.schema is not None
        form_data: Optional[FormData] = None
        try:
            res = self._run(self.transformer_agent, self._transform_task(self.schema), extracted_text=self.state.doc_data)
            if getattr(res, "pydantic", None) is not None:
                form_data = form_data_from_model(res.pydantic, self.schema)
            elif getattr(res, "raw", ""):
                form_data = FormData.from_field_data(json.loads(_strip_fences(res.raw)), self.schema)
        except Exception as exc:  # noqa: BLE001 - any model/parse failure degrades gracefully
            self.state.fallbacks.append(f"transform_to_form_data: {type(exc).__name__}: {exc}")
        if form_data is None or len(form_data) == 0:
            self.state.fallbacks.append("transform_to_form_data: used the rule-based transformer")
            form_data = RuleBasedTransformer().transform(self.state.doc_data, self.schema)
        self.state.form_data = form_data.to_field_data()
        self.state.status = "form_ready"
        return self.state.status

    @listen(transform_to_form_data)
    def fill_form(self, prev: str) -> str:
        assert self.schema is not None
        context = self.schema.context or self.schema.title
        try:
            self._run(
                self.filler_agent, self.fill_task,
                form=self.state.blank_form_path, data=json.dumps(self.state.form_data),
                output=self.state.output_path, context=context,
            )
        except Exception as exc:  # noqa: BLE001
            self.state.fallbacks.append(f"fill_form: {type(exc).__name__}: {exc}")
        summary = dict(self.fill_tool.last_summary)
        if not Path(self.state.output_path).is_file():
            self.state.fallbacks.append("fill_form: agent did not produce the file, ran the filler directly")
            result = get_filler(self.backend_name, confidence_threshold=self.settings.confidence_threshold).fill(
                self.state.blank_form_path, self.state.form_data, self.state.output_path, context=context,
            )
            summary = {"fields_filled": result.fields_filled, "fields_not_found": result.fields_not_found}
        self.state.fields_filled = list(summary.get("fields_filled", []))
        self.state.fields_not_found = list(summary.get("fields_not_found", []))
        self.state.out = self.state.output_path
        self.state.status = "done"
        return self.state.status

    @listen(fill_form)
    def finalize(self, prev: str) -> Dict[str, Any]:
        self.state.status = "completed"
        return {
            "success": True,
            "status": self.state.status,
            "form_type": self.schema.form_type if self.schema else "",
            "form_data": dict(self.state.form_data),
            "output_path": self.state.out,
            "fields_filled": list(self.state.fields_filled),
            "fields_not_found": list(self.state.fields_not_found),
            "backend": self.backend_name,
            "mode": "crewai",
            "model": self.settings.model,
            "fallbacks": list(self.state.fallbacks),
            "document_markdown": self.state.doc_data,
        }


def run_flow(
    document_file: str,
    blank_form_path: str,
    schema: Union[str, Path, FormSchema, Dict[str, Any]],
    output_path: str = "",
    settings: Optional[Settings] = None,
    backend: Optional[str] = None,
) -> Dict[str, Any]:
    """Convenience wrapper: build the flow, set its state and kick it off."""
    flow = FormFillingFlow(settings=settings, backend=backend, schema=schema)
    flow.state.document_file = str(document_file)
    flow.state.blank_form_path = str(blank_form_path)
    flow.state.form_schema_path = str(schema) if isinstance(schema, (str, Path)) else ""
    flow.state.output_path = str(output_path or "")
    return flow.kickoff()
