"""Multi-agent form filling: scan a document, structure its data, fill a PDF form.

Public API (none of these import CrewAI; the agentic flow lives in ``form_filling_agent.flow``):

    from form_filling_agent import run_form_filling, run_pipeline, FormSchema

    result = run_form_filling("samples/user-identity.pdf", "samples/fw9-blank.pdf",
                              "schemas/w9.yaml", "output/fw9_completed.pdf", mode="offline")
"""
from .config import Settings
from .documents import DatalabConverter, LocalConverter, get_converter
from .extract import RuleBasedTransformer, parse_labels, transform_document
from .fillers import DatalabFormFiller, FillResult, LocalAcroFormFiller, get_filler, inspect_fields, read_field_values
from .pipeline import load_schema, run_pipeline
from .run import run_form_filling
from .schemas import FieldSpec, FieldValue, FlowState, FormData, FormSchema

__all__ = [
    "DatalabConverter", "DatalabFormFiller", "FieldSpec", "FieldValue", "FillResult", "FlowState",
    "FormData", "FormSchema", "LocalAcroFormFiller", "LocalConverter", "RuleBasedTransformer",
    "Settings", "get_converter", "get_filler", "inspect_fields", "load_schema", "parse_labels",
    "read_field_values", "run_form_filling", "run_pipeline", "transform_document",
]
__version__ = "0.1.0"
