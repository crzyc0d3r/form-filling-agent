"""Single entry point: pick a mode (offline pipeline or CrewAI flow) and run it."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

from .config import Settings
from .pipeline import Progress, run_pipeline
from .schemas import FormSchema


def run_form_filling(
    document_file: str,
    blank_form_path: str,
    schema: Union[str, Path, FormSchema, Dict[str, Any]],
    output_path: str = "",
    *,
    mode: str = "auto",
    backend: str = "auto",
    settings: Optional[Settings] = None,
    progress: Progress = None,
) -> Dict[str, Any]:
    """Fill ``blank_form_path`` with data found in ``document_file`` according to ``schema``.

    ``mode``: ``auto`` | ``offline`` | ``crewai``; ``backend``: ``auto`` | ``local`` | ``datalab``.
    The result dict always contains ``success``, ``status``, ``form_type``, ``form_data``,
    ``output_path``, ``fields_filled``, ``fields_not_found``, ``backend``, ``mode`` and
    ``mode_reason``.
    """
    settings = settings or Settings.from_env()
    resolved_mode, mode_reason = settings.resolve_mode(mode)
    resolved_backend, backend_reason = settings.resolve_backend(backend)

    if resolved_mode == "crewai":
        from .flow import run_flow  # imported lazily: needs CrewAI

        if progress:
            progress("mode", f"crewai ({mode_reason}); backend {resolved_backend} ({backend_reason})")
        result = run_flow(document_file, blank_form_path, schema, output_path, settings=settings, backend=resolved_backend)
    else:
        if progress:
            progress("mode", f"offline ({mode_reason}); backend {resolved_backend} ({backend_reason})")
        result = run_pipeline(
            document_file, blank_form_path, schema, output_path, backend=resolved_backend, progress=progress,
        )
        result["mode"] = "offline"
    result["mode_reason"] = mode_reason
    result["backend_reason"] = backend_reason
    return result
