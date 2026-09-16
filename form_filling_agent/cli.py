"""Command line interface.

    python -m form_filling_agent --document samples/user-identity.pdf \\
        --form samples/fw9-blank.pdf --schema schemas/w9.yaml --out output/fw9_completed.pdf

    python -m form_filling_agent --list-fields samples/fw9-blank.pdf     # inspect a PDF's fields
    python -m form_filling_agent --extract-only --document ... --schema ...  # show the field data
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .config import BACKENDS, MODES, Settings
from .documents import get_converter
from .extract import RuleBasedTransformer
from .fillers import inspect_fields, read_field_values
from .pipeline import load_schema
from .run import run_form_filling


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="form_filling_agent",
        description="Scan a source document, structure its data with a schema, and fill a PDF form.",
    )
    parser.add_argument("--document", "-d", help="source document (PDF, markdown or text; images need the Datalab backend)")
    parser.add_argument("--form", "-f", help="blank form PDF to fill")
    parser.add_argument("--schema", "-s", help="form schema YAML/JSON (see schemas/)")
    parser.add_argument("--out", "-o", default="", help="where to write the completed form (default: output/<form>_completed.pdf)")
    parser.add_argument("--mode", choices=MODES, default="auto", help="offline pipeline or CrewAI agents (default: auto)")
    parser.add_argument("--offline", action="store_true", help="shortcut for --mode offline --backend local")
    parser.add_argument("--backend", choices=BACKENDS, default="auto", help="document converter + form filler backend")
    parser.add_argument("--json", dest="json_out", help="also write the result as JSON to this path")
    parser.add_argument("--list-fields", metavar="PDF", help="print the fillable fields of a PDF and exit")
    parser.add_argument("--extract-only", action="store_true", help="stop after the transform step and print the field data")
    parser.add_argument("--show-values", action="store_true", help="after filling, read the values back from the output PDF")
    parser.add_argument("--quiet", "-q", action="store_true", help="only print the final summary")
    return parser


def _print_fields(pdf: str) -> int:
    fields = inspect_fields(pdf)
    if not fields:
        print(f"{pdf}: no fillable (AcroForm) fields found")
        return 1
    print(f"{pdf}: {len(fields)} fillable field(s)")
    for f in fields:
        extra = f" states={f.states}" if f.states else ""
        tooltip = f" -- {f.tooltip}" if f.tooltip else ""
        print(f"  [{f.field_type:8}] {f.name}{tooltip}{extra}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_fields:
        return _print_fields(args.list_fields)

    missing = [name for name in ("document", "schema") if not getattr(args, name)]
    if not args.extract_only and not args.form:
        missing.append("form")
    if missing:
        parser.error("missing required argument(s): " + ", ".join(f"--{m}" for m in missing))

    mode, backend = args.mode, args.backend
    if args.offline:
        mode, backend = "offline", "local"

    def progress(step: str, message: str) -> None:
        if not args.quiet:
            print(f"[{step}] {message}")

    try:
        if args.extract_only:
            settings = Settings.from_env()
            resolved_backend, reason = settings.resolve_backend(backend)
            progress("mode", f"extract-only; backend {resolved_backend} ({reason})")
            schema = load_schema(args.schema)
            markdown = get_converter(resolved_backend).convert(args.document)
            data, trace = RuleBasedTransformer().transform_with_report(markdown, schema)
            for line in trace:
                progress("transform", line)
            print(data.to_json())
            missing_required = data.missing_required(schema)
            if missing_required:
                print(f"missing required fields: {', '.join(missing_required)}", file=sys.stderr)
                return 2
            return 0

        result = run_form_filling(
            args.document, args.form, args.schema, args.out, mode=mode, backend=backend, progress=progress,
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print()
    print(f"status:     {result['status']} ({result.get('mode')} mode, {result.get('backend')} backend)")
    print(f"form type:  {result['form_type']}")
    print(f"output:     {result['output_path']}")
    print(f"filled:     {', '.join(result['fields_filled']) or '-'}")
    print(f"not found:  {', '.join(result['fields_not_found']) or '-'}")
    if result.get("fallbacks"):
        print("fallbacks:  " + "; ".join(result["fallbacks"]))
    if not args.quiet:
        print("form data:")
        for key, item in result["form_data"].items():
            print(f"  {key:28} {item['value']!r}  ({item['description']})")
    if args.show_values and Path(result["output_path"]).suffix.lower() == ".pdf":
        print("values read back from the completed PDF:")
        for name, value in read_field_values(result["output_path"]).items():
            if value and value != "/Off":
                print(f"  {name:28} {value!r}")
    if args.json_out:
        payload = {k: v for k, v in result.items() if k != "document_markdown"}
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"result json: {args.json_out}")
    return 0 if result.get("success") else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
