"""Typed records shared by every stage of the form-filling workflow.

* :class:`FieldSpec` / :class:`FormSchema` -- a form definition loaded from YAML (or JSON).
  Each field carries a *description* (used by the semantic field matcher and by the LLM
  prompt) plus optional extraction hints used by the deterministic transformer.
* :class:`FieldValue` / :class:`FormData` -- the structured data handed to the form filler,
  i.e. the ``{"key": {"value": ..., "description": ...}}`` shape the Datalab API expects.
* :class:`FlowState` -- the state object that flows through the four workflow steps.

Everything here is plain dataclasses so it can be imported without CrewAI or pydantic.
``build_pydantic_form_model`` builds a pydantic model *on demand* for the agentic path,
where the LLM output is validated against the schema keys.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

FIELD_KINDS = ("text", "checkbox", "date")


@dataclass
class FieldSpec:
    """One target field of a form.

    Attributes:
        key: Stable identifier used as the ``field_data`` key (e.g. ``ssn_1``).
        description: Human description that helps the matcher / LLM locate the PDF field
            (e.g. ``"Social security number first 3 digits (Part I - box 1)"``).
        sources: Labels that may hold the value in the *source* document
            (``"Name: JOHN SMITH"`` -> label ``name``). Matched case-insensitively.
        pattern: Optional regex applied to the whole document as a fallback; the first
            capture group (or the whole match) becomes the value.
        compose: Optional template such as ``"{city}, {state} {zip}"`` built from *labels*
            (or already-resolved field keys) when the combined label is absent.
        derive: Optional ``{"from": <key-or-label>, "transform": <name>, ...}`` that
            derives the value from another field/label (e.g. splitting an SSN).
        default: Literal default, or the special value ``"today"`` for date fields.
        required: Whether a missing value should be reported as a problem.
        kind: ``text`` | ``checkbox`` | ``date``.
        match_any: For checkboxes: the box is ticked when the source value contains any of
            these substrings (case-insensitive).
    """

    key: str
    description: str
    sources: List[str] = field(default_factory=list)
    pattern: Optional[str] = None
    compose: Optional[str] = None
    derive: Optional[Dict[str, Any]] = None
    default: Optional[str] = None
    required: bool = False
    kind: str = "text"
    match_any: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.key or not self.key.replace("_", "").isalnum():
            raise ValueError(f"field key must be alphanumeric/underscore, got {self.key!r}")
        if self.kind not in FIELD_KINDS:
            raise ValueError(f"field {self.key}: kind must be one of {FIELD_KINDS}, got {self.kind!r}")
        if not self.description:
            raise ValueError(f"field {self.key}: description is required")

    @classmethod
    def from_dict(cls, key: str, data: Dict[str, Any]) -> "FieldSpec":
        if isinstance(data, str):  # shorthand: key: "description"
            data = {"description": data}
        allowed = {f for f in cls.__dataclass_fields__}  # noqa: E501
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"field {key}: unknown option(s) {sorted(unknown)}")
        try:
            return cls(key=key, **data)
        except TypeError as exc:
            # A missing required option (e.g. no description) surfaces from the
            # dataclass as TypeError; callers validating user-supplied YAML expect
            # every schema problem to be a ValueError.
            raise ValueError(f"field {key}: {exc}") from exc


@dataclass
class FormSchema:
    """A form definition: which fields to produce and how to describe them."""

    form_type: str
    title: str
    fields: List[FieldSpec]
    context: str = ""

    def __post_init__(self) -> None:
        keys = [f.key for f in self.fields]
        dupes = {k for k in keys if keys.count(k) > 1}
        if dupes:
            raise ValueError(f"duplicate field keys in schema {self.form_type}: {sorted(dupes)}")

    # -- construction -----------------------------------------------------------------
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FormSchema":
        if "fields" not in data or not data["fields"]:
            raise ValueError("schema needs a non-empty 'fields' mapping")
        raw_fields = data["fields"]
        if isinstance(raw_fields, dict):
            specs = [FieldSpec.from_dict(k, v or {}) for k, v in raw_fields.items()]
        else:  # list form: [{key: ..., description: ...}, ...]
            specs = [FieldSpec.from_dict(item.pop("key"), item) for item in raw_fields]
        return cls(
            form_type=str(data.get("form_type") or data.get("name") or "form"),
            title=str(data.get("title") or data.get("form_type") or "Form"),
            context=str(data.get("context") or ""),
            fields=specs,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "FormSchema":
        text = Path(path).read_text(encoding="utf-8")
        return cls.from_text(text, suffix=Path(path).suffix.lower())

    @classmethod
    def from_text(cls, text: str, suffix: str = ".yaml") -> "FormSchema":
        if suffix == ".json":
            data = json.loads(text)
        else:
            import yaml  # PyYAML is a core dependency

            data = yaml.safe_load(text)
        if not isinstance(data, dict):
            raise ValueError("schema document must be a mapping")
        return cls.from_dict(data)

    # -- helpers ----------------------------------------------------------------------
    @property
    def keys(self) -> List[str]:
        return [f.key for f in self.fields]

    def get(self, key: str) -> FieldSpec:
        for f in self.fields:
            if f.key == key:
                return f
        raise KeyError(key)

    def required_keys(self) -> List[str]:
        return [f.key for f in self.fields if f.required]

    def field_instructions(self) -> str:
        """``key: description`` lines -- the text injected into agent prompts."""
        return "\n".join(f"- {f.key}: {f.description}" for f in self.fields)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "form_type": self.form_type,
            "title": self.title,
            "context": self.context,
            "fields": {
                f.key: {k: v for k, v in asdict(f).items() if k != "key" and v not in (None, [], False, "text")}
                for f in self.fields
            },
        }


@dataclass
class FieldValue:
    value: str
    description: str

    def to_dict(self) -> Dict[str, str]:
        return {"value": self.value, "description": self.description}


@dataclass
class FormData:
    """Structured field data: the payload for the form filler."""

    fields: Dict[str, FieldValue] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.fields)

    def __contains__(self, key: str) -> bool:
        return key in self.fields

    def get(self, key: str) -> Optional[str]:
        fv = self.fields.get(key)
        return fv.value if fv else None

    def to_field_data(self) -> Dict[str, Dict[str, str]]:
        """The ``{"key": {"value": ..., "description": ...}}`` mapping used by the API."""
        return {k: v.to_dict() for k, v in self.fields.items()}

    @classmethod
    def from_field_data(cls, data: Dict[str, Any], schema: Optional[FormSchema] = None) -> "FormData":
        """Build from a ``field_data`` mapping; tolerant of LLM output quirks.

        Accepts ``{"key": {"value": ..., "description": ...}}``, ``{"key": "value"}`` and
        an outer ``{"fields": {...}}`` / ``{"form_data": {...}}`` wrapper. Empty / null values
        are dropped. When a schema is given, unknown keys are dropped and missing
        descriptions are back-filled from the schema.
        """
        if not isinstance(data, dict):
            raise ValueError("field data must be a mapping")
        for wrapper in ("fields", "form_data", "field_data"):
            if wrapper in data and isinstance(data[wrapper], dict) and (
                schema is None or wrapper not in schema.keys
            ):
                data = data[wrapper]
                break
        fields: Dict[str, FieldValue] = {}
        for key, raw in data.items():
            if schema is not None and key not in schema.keys:
                continue
            if isinstance(raw, dict):
                value = raw.get("value")
                description = raw.get("description") or ""
            else:
                value, description = raw, ""
            if value is None or str(value).strip() == "":
                continue
            if not description and schema is not None:
                description = schema.get(key).description
            fields[key] = FieldValue(str(value).strip(), str(description))
        return cls(fields)

    def missing_required(self, schema: FormSchema) -> List[str]:
        return [k for k in schema.required_keys() if k not in self.fields]

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_field_data(), indent=indent, ensure_ascii=False)


@dataclass
class FlowState:
    """State carried through initialize -> extract -> transform -> fill -> finalize."""

    document_file: str = ""
    blank_form_path: str = ""
    form_schema: Optional[FormSchema] = None
    output_path: str = ""
    status: str = "pending"
    doc_data: str = ""
    form_data: Optional[FormData] = None
    out: str = ""
    fields_filled: List[str] = field(default_factory=list)
    fields_not_found: List[str] = field(default_factory=list)
    backend: str = ""
    history: List[str] = field(default_factory=list)

    def mark(self, status: str) -> None:
        self.status = status
        self.history.append(status)

    def result(self) -> Dict[str, Any]:
        return {
            "success": self.status == "completed",
            "status": self.status,
            "form_type": self.form_schema.form_type if self.form_schema else "",
            "form_data": self.form_data.to_field_data() if self.form_data else {},
            "output_path": self.out,
            "fields_filled": list(self.fields_filled),
            "fields_not_found": list(self.fields_not_found),
            "backend": self.backend,
            "steps": list(self.history),
        }


def build_pydantic_form_model(schema: FormSchema, name: Optional[str] = None):
    """Create a pydantic model whose attributes are the schema keys (agentic path only).

    The LLM is asked to return ``{"name": {"value": ..., "description": ...}, ...}``; this
    model validates that output. Optional fields default to ``None`` so a partially filled
    answer still parses. Requires ``pydantic`` (installed with CrewAI).
    """
    from pydantic import BaseModel, Field, create_model  # imported lazily on purpose

    class FieldValueModel(BaseModel):
        value: str = Field(description="The value to write into the form")
        description: str = Field(description="What the value represents / which form field it belongs to")

    definitions: Dict[str, Any] = {}
    for spec in schema.fields:
        if spec.required:
            definitions[spec.key] = (FieldValueModel, Field(description=spec.description))
        else:
            definitions[spec.key] = (Optional[FieldValueModel], Field(default=None, description=spec.description))
    model_name = name or f"{schema.form_type.title().replace('-', '').replace('_', '')}FormData"
    return create_model(model_name, **definitions)


def form_data_from_model(instance: Any, schema: FormSchema) -> FormData:
    """Convert a validated pydantic instance (from :func:`build_pydantic_form_model`)."""
    dump = instance.model_dump() if hasattr(instance, "model_dump") else dict(instance)
    return FormData.from_field_data(dump, schema)


def ensure_iterable_of_str(values: Iterable[Any]) -> List[str]:
    return [str(v) for v in values]
