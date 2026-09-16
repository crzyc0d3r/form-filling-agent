"""Agent personas and task prompts for the three-agent workflow (framework-neutral).

The CrewAI flow turns these into ``Agent`` / ``Task`` objects; the offline path only uses
the prompt helpers for the Streamlit "schema details" panel. Placeholders (``{form_name}``,
``{field_instructions}``, ``{document}`` ...) are filled by CrewAI from ``kickoff(inputs=)``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from .schemas import FormSchema


@dataclass(frozen=True)
class Persona:
    role: str
    goal: str
    backstory: str


@dataclass(frozen=True)
class TaskSpec:
    description: str
    expected_output: str


SCANNER = Persona(
    role="Document Scanner Specialist",
    goal="Extract all information from uploaded documents.",
    backstory="You are a document analyst with experience in OCR.",
)

TRANSFORMER = Persona(
    role="Form Data Transformer",
    goal="Transform extracted data into fields for {form_name}",
    backstory=(
        "You are a specialist with expertise in {form_name}. "
        "The form has these fields: {field_instructions}"
    ),
)

FILLER = Persona(
    role="Form Filler",
    goal="Map extracted data to correct form {form_name} fields",
    backstory="You excel at matching extracted data to fields",
)

SCAN_TASK = TaskSpec(
    description="Extract info from document: {document}",
    expected_output="All extracted text content from document.",
)

TRANSFORM_TASK = TaskSpec(
    description=(
        "Transform extracted data to {form_name} field. "
        "Input: {extracted_text}, Map fields: {field_instructions}. "
        "Return one JSON object whose keys are exactly the field keys listed above; "
        "every key maps to an object with 'value' (the text to write into the form) and "
        "'description' (which form field it belongs to). Omit keys you cannot fill; never invent data."
    ),
    expected_output="JSON with fields as 'value', 'description'",
)

FILL_TASK = TaskSpec(
    description=(
        "Fill out form using provided form data. "
        "Blank Form: {form}, Form Data: {data}, Output: {output}, Context: {context}. "
        "Call the form_filler tool exactly once with these arguments."
    ),
    expected_output="Confirmation of successful form fill",
)

PERSONAS: Dict[str, Persona] = {"scanner": SCANNER, "transformer": TRANSFORMER, "filler": FILLER}
TASKS: Dict[str, TaskSpec] = {"scan": SCAN_TASK, "transform": TRANSFORM_TASK, "fill": FILL_TASK}


def prompt_inputs(schema: FormSchema) -> Dict[str, str]:
    """The schema-derived placeholder values shared by every task."""
    return {
        "form_name": schema.title,
        "field_instructions": schema.field_instructions(),
        "context": schema.context or schema.title,
    }


def render(template: str, **values: str) -> str:
    """Fill ``{placeholders}`` while leaving unknown ones untouched (used for previews)."""
    out = template
    for key, value in values.items():
        out = out.replace("{" + key + "}", str(value))
    return out
