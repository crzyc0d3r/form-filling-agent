"""Form-filling backends: structured field data -> filled PDF.

* :class:`LocalAcroFormFiller` -- offline. Fills *native* PDF form fields (AcroForm) with
  ``pypdf``. Data keys are matched to PDF fields semantically: each key + description is
  compared with each field's name + tooltip (``/TU``) by token overlap, then a greedy
  one-to-one assignment keeps every match above ``confidence_threshold``. Text fields get
  the value, checkboxes are ticked for truthy values. Scanned / image forms are *not*
  supported by this backend.
* :class:`DatalabFormFiller` -- the Datalab form-filling API (native fields, visual fields
  on flat PDFs, and images) via ``datalab-python-sdk``. Needs ``DATALAB_API_KEY``.

Both return a :class:`FillResult` with ``fields_filled`` / ``fields_not_found`` so callers
can report exactly what happened.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Set, Tuple

TRUTHY = {"yes", "true", "1", "x", "checked", "on", "y"}
FALSY = {"no", "false", "0", "off", "unchecked", "n"}
STOPWORDS = {
    "the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "is", "if", "as", "by",
    "this", "that", "your", "you", "entry", "required", "enter", "please", "field", "form",
}


@dataclass
class FillResult:
    output_path: str
    fields_filled: List[str]
    fields_not_found: List[str]
    backend: str
    matches: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    details: Dict[str, Any] = field(default_factory=dict)

    @property
    def success(self) -> bool:
        return bool(self.fields_filled)

    def summary(self) -> str:
        lines = [f"backend: {self.backend}", f"output: {self.output_path}",
                 f"filled ({len(self.fields_filled)}): {', '.join(self.fields_filled) or '-'}",
                 f"not found ({len(self.fields_not_found)}): {', '.join(self.fields_not_found) or '-'}"]
        return "\n".join(lines)


class FormFiller(Protocol):
    name: str

    def fill(self, form_path: str, field_data: Dict[str, Dict[str, str]], output_path: str,
             context: str = "") -> FillResult:  # pragma: no cover - protocol
        ...


# --------------------------------------------------------------------------------------
# PDF inspection helpers (shared by the local filler, the CLI and the tests)
# --------------------------------------------------------------------------------------

@dataclass
class PdfField:
    name: str
    field_type: str          # "text" | "checkbox" | "radio" | "choice" | "other"
    tooltip: str = ""
    states: List[str] = field(default_factory=list)
    value: str = ""

    @property
    def on_state(self) -> str:
        for state in self.states:
            if state != "/Off":
                return state
        return "/Yes"

    @property
    def short_name(self) -> str:
        """Last path segment without ``[0]`` suffixes: ``topmostSubform[0].f1_01[0]`` -> ``f1_01``."""
        return re.sub(r"\[\d+\]", "", self.name.split(".")[-1])


def _field_type(raw: Dict[str, Any]) -> str:
    ft = str(raw.get("/FT", ""))
    if ft == "/Tx":
        return "text"
    if ft == "/Btn":
        flags = int(raw.get("/Ff", 0) or 0)
        if flags & (1 << 15):  # radio
            return "radio"
        if flags & (1 << 16):  # pushbutton
            return "other"
        return "checkbox"
    if ft == "/Ch":
        return "choice"
    return "other"


def inspect_fields(form_path: str) -> List[PdfField]:
    """List the AcroForm fields of a PDF (empty list when the PDF has no form fields)."""
    from pypdf import PdfReader

    reader = PdfReader(str(form_path))
    fields = reader.get_fields() or {}
    out: List[PdfField] = []
    for name, raw in fields.items():
        states = [str(s) for s in raw.get("/_States_", []) or []]
        out.append(PdfField(
            name=str(name),
            field_type=_field_type(raw),
            tooltip=str(raw.get("/TU", "") or ""),
            states=states,
            value=str(raw.get("/V", "") or ""),
        ))
    return out


def read_field_values(pdf_path: str) -> Dict[str, str]:
    """``{field name: value}`` of a (filled) PDF -- handy to verify results."""
    return {f.name: f.value for f in inspect_fields(pdf_path)}


# --------------------------------------------------------------------------------------
# semantic matching
# --------------------------------------------------------------------------------------

def tokens(text: str) -> Set[str]:
    words = re.sub(r"[^a-z0-9]+", " ", text.lower().replace("&", " and ")).split()
    return {w for w in words if w not in STOPWORDS}


def match_score(key: str, description: str, pdf_field: PdfField) -> float:
    """0..1 similarity between a data field and a PDF field.

    Exact key/name equality scores 1.0. Otherwise a blend of *containment* (how much of
    the data field's vocabulary appears in the PDF field) and Jaccard overlap.
    """
    key_norm = re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_")
    name_norm = re.sub(r"[^a-z0-9]+", "_", pdf_field.short_name.lower()).strip("_")
    if key_norm and key_norm == name_norm:
        return 1.0
    a = tokens(key.replace("_", " ")) | tokens(description)
    b = tokens(pdf_field.short_name.replace("_", " ")) | tokens(pdf_field.tooltip)
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    containment = inter / len(a)
    jaccard = inter / len(a | b)
    return round(0.6 * containment + 0.4 * jaccard, 4)


def is_truthy(value: str) -> bool:
    return str(value).strip().lower() in TRUTHY


def is_checkbox_value(value: str) -> bool:
    """True for values that read as a box state, ticked *or* cleared.

    A data value of ``"no"`` must still be routed to a checkbox so the box can be
    explicitly cleared; treating only truthy values as checkbox-like made it
    impossible to ever write ``/Off``.
    """
    normalised = str(value).strip().lower()
    return len(normalised) <= 9 and (normalised in TRUTHY or normalised in FALSY)


def assign_fields(field_data: Dict[str, Dict[str, str]], pdf_fields: List[PdfField],
                  confidence_threshold: float = 0.5) -> Dict[str, Tuple[PdfField, float]]:
    """Greedy one-to-one assignment of data keys to PDF fields above the threshold."""
    candidates: List[Tuple[float, str, PdfField]] = []
    for key, item in field_data.items():
        value = str(item.get("value", "") if isinstance(item, dict) else item)
        description = str(item.get("description", "") if isinstance(item, dict) else "")
        wants_checkbox = is_checkbox_value(value)
        for pdf_field in pdf_fields:
            if pdf_field.field_type == "other":
                continue
            score = match_score(key, description, pdf_field)
            if score <= 0:
                continue
            checkbox_like = pdf_field.field_type in ("checkbox", "radio")
            if wants_checkbox != checkbox_like:
                score *= 0.5  # type mismatch: still possible, but discouraged
            candidates.append((score, key, pdf_field))
    candidates.sort(key=lambda c: (-c[0], c[1], c[2].name))
    assigned: Dict[str, Tuple[PdfField, float]] = {}
    used: Set[str] = set()
    for score, key, pdf_field in candidates:
        if score < confidence_threshold or key in assigned or pdf_field.name in used:
            continue
        assigned[key] = (pdf_field, score)
        used.add(pdf_field.name)
    return assigned


# --------------------------------------------------------------------------------------
# backends
# --------------------------------------------------------------------------------------

class LocalAcroFormFiller:
    """Fill native PDF form fields with pypdf (offline)."""

    name = "local"

    def __init__(self, confidence_threshold: float = 0.5, flatten: bool = False) -> None:
        self.confidence_threshold = confidence_threshold
        self.flatten = flatten

    def fill(self, form_path: str, field_data: Dict[str, Dict[str, str]], output_path: str,
             context: str = "") -> FillResult:
        from pypdf import PdfReader, PdfWriter

        if not Path(form_path).is_file():
            raise FileNotFoundError(f"blank form not found: {form_path}")
        pdf_fields = inspect_fields(form_path)
        if not pdf_fields:
            raise ValueError(
                f"{Path(form_path).name} has no fillable (AcroForm) fields. The local backend "
                "cannot fill flat or scanned forms; use the Datalab backend for those."
            )
        assigned = assign_fields(field_data, pdf_fields, self.confidence_threshold)

        values: Dict[str, str] = {}
        matches: Dict[str, Dict[str, Any]] = {}
        for key, (pdf_field, score) in assigned.items():
            raw = field_data[key]
            value = str(raw.get("value", "") if isinstance(raw, dict) else raw)
            if pdf_field.field_type in ("checkbox", "radio"):
                values[pdf_field.name] = pdf_field.on_state if is_truthy(value) else "/Off"
            else:
                values[pdf_field.name] = value
            matches[key] = {"pdf_field": pdf_field.name, "tooltip": pdf_field.tooltip,
                            "type": pdf_field.field_type, "score": score, "value": values[pdf_field.name]}

        reader = PdfReader(str(form_path))
        writer = PdfWriter(clone_from=reader)
        for page in writer.pages:
            writer.update_page_form_field_values(page, values, auto_regenerate=False, flatten=self.flatten)
        writer.set_need_appearances_writer(True)
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("wb") as handle:
            writer.write(handle)

        filled = [k for k in field_data if k in assigned]
        not_found = [k for k in field_data if k not in assigned]
        return FillResult(str(out), filled, not_found, self.name, matches,
                          details={"pdf_fields": len(pdf_fields), "threshold": self.confidence_threshold,
                                   "context": context})


class DatalabFormFiller:
    """Datalab AI-powered form filling (native, visual and image forms)."""

    name = "datalab"

    def __init__(self, api_key: Optional[str] = None, confidence_threshold: float = 0.7,
                 skip_cache: bool = True) -> None:
        self.api_key = api_key or os.environ.get("DATALAB_API_KEY")
        if not self.api_key:
            raise RuntimeError("DATALAB_API_KEY is not set")
        self.confidence_threshold = confidence_threshold
        self.skip_cache = skip_cache
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from datalab_sdk import DatalabClient
            except ImportError as exc:  # pragma: no cover - depends on environment
                raise RuntimeError("pip install datalab-python-sdk to use the Datalab backend") from exc
            self._client = DatalabClient(api_key=self.api_key)
        return self._client

    def fill(self, form_path: str, field_data: Dict[str, Dict[str, str]], output_path: str,
             context: str = "") -> FillResult:
        from datalab_sdk import FormFillingOptions

        if not Path(form_path).is_file():
            raise FileNotFoundError(f"blank form not found: {form_path}")
        options = FormFillingOptions(
            field_data=field_data,
            confidence_threshold=self.confidence_threshold,
            skip_cache=self.skip_cache,
            context=context or None,
        )
        result = self._get_client().fill(form_path, options=options)
        if not getattr(result, "success", True):
            raise RuntimeError(f"Datalab form filling failed: {getattr(result, 'error', 'unknown error')}")
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        result.save_output(str(out))
        return FillResult(
            str(out),
            [str(f) for f in (result.fields_filled or [])],
            [str(f) for f in (result.fields_not_found or [])],
            self.name,
            details={"page_count": getattr(result, "page_count", None),
                     "runtime": getattr(result, "runtime", None),
                     "output_format": getattr(result, "output_format", None)},
        )


def get_filler(backend: str = "auto", **kwargs) -> FormFiller:
    """``backend`` is ``auto`` | ``local`` | ``datalab``."""
    from .documents import datalab_available

    backend = (backend or "auto").lower()
    if backend == "auto":
        backend = "datalab" if datalab_available() else "local"
    if backend == "local":
        return LocalAcroFormFiller(**kwargs)
    if backend == "datalab":
        return DatalabFormFiller(**kwargs)
    raise ValueError(f"unknown filler backend {backend!r} (use auto, local or datalab)")
