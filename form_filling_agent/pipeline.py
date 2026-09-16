"""The four-step workflow without any agent framework.

``initialize -> extract_document_data -> transform_to_form_data -> fill_form -> finalize``

Each step takes the shared :class:`FlowState`, does one thing and advances ``state.status``,
mirroring the CrewAI flow in :mod:`form_filling_agent.flow`. The steps are plain functions
so they can be unit-tested, reused by the Streamlit app and called from the CrewAI flow as
deterministic fallbacks. Backends are injected:

* ``converter``   -- :class:`~form_filling_agent.documents.DocumentConverter`
* ``transformer`` -- anything with ``transform(markdown, schema) -> FormData``
* ``filler``      -- :class:`~form_filling_agent.fillers.FormFiller`
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Protocol, Union

from .documents import DocumentConverter, get_converter
from .extract import RuleBasedTransformer
from .fillers import FormFiller, get_filler
from .schemas import FlowState, FormData, FormSchema

Progress = Optional[Callable[[str, str], None]]


class Transformer(Protocol):
    name: str

    def transform(self, markdown: str, schema: FormSchema) -> FormData:  # pragma: no cover
        ...


def _notify(progress: Progress, step: str, message: str) -> None:
    if progress:
        progress(step, message)


def load_schema(schema: Union[str, Path, FormSchema, Dict[str, Any]]) -> FormSchema:
    """Accept a path, a mapping or an already-built :class:`FormSchema`."""
    if isinstance(schema, FormSchema):
        return schema
    if isinstance(schema, dict):
        return FormSchema.from_dict(schema)
    return FormSchema.from_yaml(schema)


# --------------------------------------------------------------------------------------
# steps
# --------------------------------------------------------------------------------------

def initialize(state: FlowState, progress: Progress = None) -> FlowState:
    """Validate inputs, load the schema, create the output folder."""
    if not state.document_file or not Path(state.document_file).is_file():
        raise FileNotFoundError(f"source document not found: {state.document_file!r}")
    if not state.blank_form_path or not Path(state.blank_form_path).is_file():
        raise FileNotFoundError(f"blank form not found: {state.blank_form_path!r}")
    if state.form_schema is None:
        raise ValueError("a form schema is required")
    if not state.output_path:
        stem = Path(state.blank_form_path).stem
        state.output_path = str(Path("output") / f"{stem}_completed.pdf")
    Path(state.output_path).parent.mkdir(parents=True, exist_ok=True)
    state.mark("initialized")
    _notify(progress, "initialize", f"schema {state.form_schema.form_type} with {len(state.form_schema.fields)} fields")
    return state


def extract_document_data(state: FlowState, converter: DocumentConverter, progress: Progress = None) -> FlowState:
    """Step 2 -- document conversion / OCR: source document -> markdown."""
    _notify(progress, "extract_document_data", f"converting {Path(state.document_file).name} with {converter.name}")
    state.doc_data = converter.convert(state.document_file)
    if not state.doc_data.strip():
        raise ValueError("document conversion returned no text")
    state.mark("data_extracted")
    _notify(progress, "extract_document_data", f"{len(state.doc_data)} characters of markdown")
    return state


def transform_to_form_data(state: FlowState, transformer: Transformer, progress: Progress = None) -> FlowState:
    """Step 3 -- structure the text into ``{key: {value, description}}`` per the schema."""
    assert state.form_schema is not None
    _notify(progress, "transform_to_form_data", f"structuring with {transformer.name}")
    state.form_data = transformer.transform(state.doc_data, state.form_schema)
    missing = state.form_data.missing_required(state.form_schema)
    if missing:
        raise ValueError(f"required fields could not be extracted: {', '.join(missing)}")
    state.mark("form_ready")
    _notify(progress, "transform_to_form_data", f"{len(state.form_data)} fields ready")
    return state


def fill_form(state: FlowState, filler: FormFiller, progress: Progress = None) -> FlowState:
    """Step 4 -- semantic field matching + writing the completed form."""
    assert state.form_schema is not None and state.form_data is not None
    _notify(progress, "fill_form", f"filling {Path(state.blank_form_path).name} with {filler.name}")
    result = filler.fill(
        state.blank_form_path,
        state.form_data.to_field_data(),
        state.output_path,
        context=state.form_schema.context or state.form_schema.title,
    )
    state.out = result.output_path
    state.fields_filled = list(result.fields_filled)
    state.fields_not_found = list(result.fields_not_found)
    state.backend = result.backend
    state.mark("done")
    _notify(progress, "fill_form", f"{len(result.fields_filled)} filled, {len(result.fields_not_found)} not found")
    return state


def finalize(state: FlowState, progress: Progress = None) -> Dict[str, Any]:
    """Step 5 -- final status payload."""
    if state.status == "done":
        state.mark("completed")
    _notify(progress, "finalize", state.status)
    return state.result()


# --------------------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------------------

def run_pipeline(
    document_file: str,
    blank_form_path: str,
    schema: Union[str, Path, FormSchema, Dict[str, Any]],
    output_path: str = "",
    *,
    backend: str = "auto",
    converter: Optional[DocumentConverter] = None,
    transformer: Optional[Transformer] = None,
    filler: Optional[FormFiller] = None,
    progress: Progress = None,
) -> Dict[str, Any]:
    """Run all steps and return the result dict (see :meth:`FlowState.result`).

    ``backend`` (``auto`` | ``local`` | ``datalab``) selects the converter and filler when
    they are not injected explicitly. The transformer defaults to the rule-based one.
    """
    state = FlowState(
        document_file=str(document_file),
        blank_form_path=str(blank_form_path),
        form_schema=load_schema(schema),
        output_path=str(output_path or ""),
    )
    converter = converter or get_converter(backend)
    transformer = transformer or RuleBasedTransformer()
    filler = filler or get_filler(backend)

    initialize(state, progress)
    extract_document_data(state, converter, progress)
    transform_to_form_data(state, transformer, progress)
    fill_form(state, filler, progress)
    result = finalize(state, progress)
    result["document_markdown"] = state.doc_data
    return result
