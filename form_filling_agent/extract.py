"""Deterministic "form data transformer": extracted markdown -> :class:`FormData`.

This is the offline stand-in for the LLM-powered transformer agent. It reads the
``label: value`` structure that OCR/markdown conversion produces for identity documents,
intake sheets and similar sources, then resolves every :class:`FieldSpec` of a schema by:

1. ``sources``  -- the first document label that matches one of the listed labels,
2. ``pattern``  -- a regex over the whole document,
3. ``compose``  -- a template built from other labels / already-resolved keys,
4. ``derive``   -- a transform of another key or label (e.g. split an SSN in three),
5. ``default``  -- a literal, or ``today`` for date fields.

Checkbox fields are ticked (value ``"yes"``) when the source value contains one of the
``match_any`` terms; unticked boxes are omitted from the output so they stay untouched.
"""
from __future__ import annotations

import datetime as _dt
import re
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from .schemas import FieldSpec, FieldValue, FormData, FormSchema

NA_TOKENS = {"", "-", "--", "n/a", "na", "none", "null", "not applicable", "[blank]", "blank"}
DATE_FORMAT = "%m/%d/%Y"

_LABEL_LINE = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:\*\*|__)?\s*([A-Za-z][^:|]{0,70}?)\s*(?:\*\*|__)?\s*[:：]\s*(?:\*\*|__)?(.*?)(?:\*\*|__)?\s*$"
)
_TABLE_ROW = re.compile(r"^\s*\|\s*([^|]+?)\s*\|\s*([^|]*?)\s*\|")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}")
_HEADING = re.compile(r"^\s*#{1,6}\s")


def normalize_label(text: str) -> str:
    """Lower-case, ``&`` -> ``and``, punctuation -> spaces, collapsed whitespace."""
    text = text.replace("&", " and ").lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _clean_value(value: str) -> str:
    value = value.strip().strip("*_").strip()
    return "" if value.lower() in NA_TOKENS else value


def parse_labels(markdown: str, known_labels: Optional[Iterable[str]] = None) -> Dict[str, str]:
    """Extract ``label -> value`` pairs from markdown.

    Understands ``Label: value`` lines (optionally bulleted / bold), two-column table rows
    and, for labels listed in ``known_labels``, a label on one line followed by its value on
    the next line (the typical OCR layout of ID cards). Keys are normalised labels; the first
    non-empty occurrence of a label wins.
    """
    known = {normalize_label(k) for k in (known_labels or [])}
    labels: Dict[str, str] = {}
    lines = markdown.splitlines()

    def put(label: str, value: str) -> None:
        key = normalize_label(label)
        value = _clean_value(value)
        if key and value and key not in labels:
            labels[key] = value

    for index, raw in enumerate(lines):
        line = raw.rstrip()
        if not line.strip() or _HEADING.match(line) or _TABLE_SEP.match(line):
            continue
        row = _TABLE_ROW.match(line)
        if row:
            put(row.group(1), row.group(2))
            continue
        pair = _LABEL_LINE.match(line)
        if pair:
            label, value = pair.group(1), pair.group(2)
            if value.strip():
                put(label, value)
                continue
            # "Label:" with the value on the next line
            nxt = lines[index + 1].strip() if index + 1 < len(lines) else ""
            if nxt and not _LABEL_LINE.match(nxt):
                put(label, nxt)
            continue
        if known and normalize_label(line) in known:
            nxt = lines[index + 1].strip() if index + 1 < len(lines) else ""
            if nxt and not _LABEL_LINE.match(nxt) and normalize_label(nxt) not in known:
                put(line, nxt)
    return labels


def lookup_label(labels: Dict[str, str], sources: Iterable[str]) -> Optional[str]:
    """First value whose label equals -- or contains as whole words -- one of ``sources``."""
    for source in sources:
        wanted = normalize_label(source)
        if not wanted:
            continue
        if wanted in labels:
            return labels[wanted]
    for source in sources:
        wanted = normalize_label(source)
        if not wanted:
            continue
        pattern = re.compile(rf"(?:^| ){re.escape(wanted)}(?: |$)")
        for label, value in labels.items():
            if pattern.search(label):
                return value
    return None


# --------------------------------------------------------------------------------------
# transforms used by ``derive``
# --------------------------------------------------------------------------------------

def _ssn_part(value: str, part: int = 1, **_: object) -> str:
    digits = re.sub(r"\D", "", value)
    if len(digits) != 9:
        raise ValueError(f"expected a 9-digit SSN, got {value!r}")
    return {1: digits[:3], 2: digits[3:5], 3: digits[5:]}[int(part)]


def _regex(value: str, pattern: str = "", group: int = 1, **_: object) -> str:
    match = re.search(pattern, value)
    if not match:
        raise ValueError(f"pattern {pattern!r} did not match {value!r}")
    return match.group(group) if match.groups() else match.group(0)


def _first_word(value: str, **_: object) -> str:
    return value.split()[0]


def _last_word(value: str, **_: object) -> str:
    return value.split()[-1]


def _all_but_last(value: str, **_: object) -> str:
    words = value.split()
    return " ".join(words[:-1]) if len(words) > 1 else value.strip()


def _before_comma(value: str, **_: object) -> str:
    return value.split(",", 1)[0].strip()


def _after_comma(value: str, **_: object) -> str:
    return value.split(",", 1)[1].strip() if "," in value else value.strip()


def _multiply(value: str, by: float = 1, **_: object) -> str:
    """``"2"`` * 2000 -> ``"4000"`` (accepts ``$1,500.50`` style input; integers stay integers)."""
    number = float(re.sub(r"[^0-9.\-]", "", value) or "nan")
    if number != number:  # NaN
        raise ValueError(f"not a number: {value!r}")
    result = number * float(by)
    return str(int(result)) if float(result).is_integer() else f"{result:.2f}"


TRANSFORMS: Dict[str, Callable[..., str]] = {
    "ssn_part": _ssn_part,
    "regex": _regex,
    "digits": lambda value, **_: re.sub(r"\D", "", value),
    "upper": lambda value, **_: value.upper(),
    "lower": lambda value, **_: value.lower(),
    "title": lambda value, **_: value.title(),
    "first_word": _first_word,
    "last_word": _last_word,
    "all_but_last": _all_but_last,
    "before_comma": _before_comma,
    "after_comma": _after_comma,
    "multiply": _multiply,
    "identity": lambda value, **_: value,
}


def apply_transform(name: str, value: str, **options) -> str:
    try:
        func = TRANSFORMS[name]
    except KeyError as exc:
        raise ValueError(f"unknown transform {name!r}; available: {sorted(TRANSFORMS)}") from exc
    return func(value, **options)


# --------------------------------------------------------------------------------------
# the transformer
# --------------------------------------------------------------------------------------

class RuleBasedTransformer:
    """Schema-driven, deterministic transformer (no LLM)."""

    name = "rules"

    def __init__(self, today: Optional[_dt.date] = None, date_format: str = DATE_FORMAT) -> None:
        self.today = today
        self.date_format = date_format

    # public API ------------------------------------------------------------------
    def transform(self, markdown: str, schema: FormSchema) -> FormData:
        data, _ = self.transform_with_report(markdown, schema)
        return data

    def transform_with_report(self, markdown: str, schema: FormSchema) -> Tuple[FormData, List[str]]:
        """Return the form data plus a human-readable trace of how each field was resolved."""
        known = [s for spec in schema.fields for s in spec.sources]
        labels = parse_labels(markdown, known_labels=known)
        resolved: Dict[str, str] = {}
        decided: Dict[str, Tuple[Optional[str], str]] = {}

        # pass 1: direct evidence (labels, regex, composition) for every field
        for spec in schema.fields:
            decided[spec.key] = self._resolve_direct(spec, labels, markdown, resolved)
            self._remember(spec, decided[spec.key][0], resolved)

        # pass 2: derived values for fields still open (may depend on keys resolved above)
        for spec in schema.fields:
            if decided[spec.key][0] is None and spec.derive:
                decided[spec.key] = self._resolve_derived(spec, labels, resolved)
                self._remember(spec, decided[spec.key][0], resolved)

        # pass 3: defaults
        for spec in schema.fields:
            if decided[spec.key][0] is None and spec.default is not None:
                decided[spec.key] = (self._default(spec), "default")
                self._remember(spec, decided[spec.key][0], resolved)

        trace = [self._describe(spec, *decided[spec.key], resolved) for spec in schema.fields]
        fields = {spec.key: FieldValue(resolved[spec.key], spec.description) for spec in schema.fields if spec.key in resolved}
        return FormData(fields), trace

    # internals -------------------------------------------------------------------
    def _remember(self, spec: FieldSpec, value: Optional[str], resolved: Dict[str, str]) -> None:
        if value is None:
            return
        if spec.kind == "checkbox":
            if self._checkbox_value(spec, value):
                resolved[spec.key] = "yes"
            return
        resolved[spec.key] = value

    def _describe(self, spec: FieldSpec, value: Optional[str], how: str, resolved: Dict[str, str]) -> str:
        if value is None:
            return f"{spec.key}: not found" + (" (required!)" if spec.required else "")
        if spec.kind == "checkbox":
            state = "ticked" if spec.key in resolved else "left blank"
            return f"{spec.key}: {state} from {how} ({value!r})"
        return f"{spec.key}: {value!r} via {how}"

    def _resolve_direct(self, spec: FieldSpec, labels: Dict[str, str], markdown: str, resolved: Dict[str, str]):
        if spec.sources:
            value = lookup_label(labels, spec.sources)
            if value:
                return value, "label"
        if spec.pattern:
            match = re.search(spec.pattern, markdown, flags=re.IGNORECASE | re.MULTILINE)
            if match:
                value = _clean_value(match.group(1) if match.groups() else match.group(0))
                if value:
                    return value, "pattern"
        if spec.compose:
            value = self._compose(spec.compose, labels, resolved)
            if value:
                return value, "compose"
        return None, "none"

    def _resolve_derived(self, spec: FieldSpec, labels: Dict[str, str], resolved: Dict[str, str]):
        options = dict(spec.derive or {})
        raw_from = options.pop("from", "")
        sources = [str(s) for s in raw_from] if isinstance(raw_from, (list, tuple)) else [str(raw_from)]
        transform = str(options.pop("transform", "identity"))
        base, origin = None, ""
        for source in sources:
            if source in resolved:
                base, origin = resolved[source], source
                break
        if base is None:
            base = lookup_label(labels, sources)
            origin = "/".join(sources)
        if base is None:
            return None, "none"
        try:
            return apply_transform(transform, base, **options), f"derive:{transform}({origin})"
        except (ValueError, IndexError):
            return None, "none"

    def _compose(self, template: str, labels: Dict[str, str], resolved: Dict[str, str]) -> Optional[str]:
        def repl(match: "re.Match[str]") -> str:
            name = match.group(1)
            value = resolved.get(name)
            if value is None:
                value = lookup_label(labels, [name])
            if value is None:
                raise KeyError(name)
            return value

        try:
            return re.sub(r"\{([^{}]+)\}", repl, template).strip()
        except KeyError:
            return None

    def _default(self, spec: FieldSpec) -> str:
        if spec.default == "today" or (spec.kind == "date" and spec.default in ("today", "now")):
            today = self.today or _dt.date.today()
            return today.strftime(self.date_format)
        return str(spec.default)

    @staticmethod
    def _checkbox_value(spec: FieldSpec, value: str) -> bool:
        lowered = value.lower()
        if spec.match_any:
            return any(term.lower() in lowered for term in spec.match_any)
        return lowered in {"yes", "true", "1", "x", "checked", "on"}


def transform_document(markdown: str, schema: FormSchema, today: Optional[_dt.date] = None) -> FormData:
    """Convenience wrapper around :class:`RuleBasedTransformer`."""
    return RuleBasedTransformer(today=today).transform(markdown, schema)
