"""Document conversion backends: turn a source document into markdown text.

Two interchangeable converters implement the same one-method protocol:

* :class:`LocalConverter` -- offline. Reads text-based PDFs with ``pypdf`` and passes
  ``.md`` / ``.txt`` files through unchanged. No OCR: scanned images will come back empty.
* :class:`DatalabConverter` -- the Datalab document-conversion API (OCR, layout analysis,
  handwriting) via ``datalab-python-sdk``. Needs ``DATALAB_API_KEY``.

``get_converter("auto")`` picks Datalab when the SDK and key are available, else local.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Protocol

TEXT_SUFFIXES = {".md", ".markdown", ".txt"}


class DocumentConverter(Protocol):
    name: str

    def convert(self, file_path: str) -> str:  # pragma: no cover - protocol
        ...


class LocalConverter:
    """Offline converter: pypdf text extraction for PDFs, pass-through for text files."""

    name = "local"

    def __init__(self, paginate: bool = False) -> None:
        self.paginate = paginate

    def convert(self, file_path: str) -> str:
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"document not found: {path}")
        suffix = path.suffix.lower()
        if suffix in TEXT_SUFFIXES:
            return path.read_text(encoding="utf-8")
        if suffix == ".pdf":
            return self._pdf_to_text(path)
        raise ValueError(
            f"LocalConverter cannot read {suffix!r} files (only PDF, markdown and text). "
            "Use the Datalab backend for images and scanned documents."
        )

    def _pdf_to_text(self, path: Path) -> str:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if self.paginate:
                text = f"<!-- page {number} -->\n{text}"
            pages.append(text)
        markdown = "\n\n".join(p for p in pages if p)
        if not markdown.strip():
            raise ValueError(
                f"no extractable text in {path.name}: it is probably a scanned image. "
                "Use the Datalab backend, which runs OCR."
            )
        return markdown


class DatalabConverter:
    """Datalab document conversion (PDF, images, Office files -> markdown)."""

    name = "datalab"

    def __init__(self, api_key: Optional[str] = None, mode: str = "accurate", max_pages: Optional[int] = None) -> None:
        self.api_key = api_key or os.environ.get("DATALAB_API_KEY")
        if not self.api_key:
            raise RuntimeError("DATALAB_API_KEY is not set")
        self.mode = mode
        self.max_pages = max_pages
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from datalab_sdk import DatalabClient
            except ImportError as exc:  # pragma: no cover - depends on environment
                raise RuntimeError("pip install datalab-python-sdk to use the Datalab backend") from exc
            self._client = DatalabClient(api_key=self.api_key)
        return self._client

    def convert(self, file_path: str) -> str:
        from datalab_sdk import ConvertOptions

        if not Path(file_path).is_file():
            raise FileNotFoundError(f"document not found: {file_path}")
        options = ConvertOptions(output_format="markdown", mode=self.mode, max_pages=self.max_pages)
        result = self._get_client().convert(file_path, options=options)
        if not getattr(result, "success", True):
            raise RuntimeError(f"Datalab conversion failed: {getattr(result, 'error', 'unknown error')}")
        return result.markdown or ""


def datalab_available() -> bool:
    if not os.environ.get("DATALAB_API_KEY"):
        return False
    try:
        import datalab_sdk  # noqa: F401
    except ImportError:
        return False
    return True


def get_converter(backend: str = "auto", **kwargs) -> DocumentConverter:
    """``backend`` is ``auto`` | ``local`` | ``datalab``."""
    backend = (backend or "auto").lower()
    if backend == "auto":
        backend = "datalab" if datalab_available() else "local"
    if backend == "local":
        return LocalConverter(**kwargs)
    if backend == "datalab":
        return DatalabConverter(**kwargs)
    raise ValueError(f"unknown converter backend {backend!r} (use auto, local or datalab)")
