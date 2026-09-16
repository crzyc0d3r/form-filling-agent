"""Settings from the environment / ``.env`` and mode resolution.

Modes:

* ``offline`` -- deterministic pipeline (pypdf + rule-based transformer). Always available.
* ``crewai``  -- the three-agent CrewAI flow with an LLM (default MiniMax M2.1 via
  OpenRouter) and, by default, the Datalab tools.
* ``auto``    -- ``crewai`` when CrewAI *and* an LLM key are installed/set, else ``offline``.

Backends (document converter + form filler): ``local`` | ``datalab`` | ``auto``.
"""
from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

DEFAULT_MODEL = "openrouter/minimax/minimax-m2.1"
MODES = ("auto", "offline", "crewai")
BACKENDS = ("auto", "local", "datalab")


def load_dotenv(path: str = ".env", override: bool = False) -> Dict[str, str]:
    """Tiny ``.env`` reader (``KEY=value``, ``#`` comments, optional quotes)."""
    loaded: Dict[str, str] = {}
    file = Path(path)
    if not file.is_file():
        return loaded
    for raw in file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip("'\"")
        if key and (override or key not in os.environ):
            os.environ[key] = value
            loaded[key] = value
    return loaded


def _installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


@dataclass
class Settings:
    model: str = DEFAULT_MODEL
    openrouter_api_key: Optional[str] = None
    datalab_api_key: Optional[str] = None
    backend: str = "auto"
    mode: str = "auto"
    confidence_threshold: float = 0.7
    verbose: bool = False
    extra_llm_kwargs: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_env(cls, dotenv: Optional[str] = ".env") -> "Settings":
        if dotenv:
            load_dotenv(dotenv)
        env = os.environ
        return cls(
            model=env.get("FORM_AGENT_MODEL", DEFAULT_MODEL),
            openrouter_api_key=env.get("OPENROUTER_API_KEY") or None,
            datalab_api_key=env.get("DATALAB_API_KEY") or None,
            backend=env.get("FORM_AGENT_BACKEND", "auto").lower(),
            mode=env.get("FORM_AGENT_MODE", "auto").lower(),
            confidence_threshold=float(env.get("FORM_AGENT_CONFIDENCE", "0.7")),
            verbose=env.get("FORM_AGENT_VERBOSE", "").lower() in ("1", "true", "yes"),
        )

    # -- capability checks --------------------------------------------------------
    @property
    def crewai_installed(self) -> bool:
        return _installed("crewai")

    @property
    def datalab_installed(self) -> bool:
        return _installed("datalab_sdk")

    @property
    def llm_key_available(self) -> bool:
        """Any key the configured model could use (OpenRouter, OpenAI-compatible, or a local model)."""
        if self.model.startswith(("ollama/", "ollama_chat/")):
            return True
        if self.model.startswith("openrouter/"):
            return bool(self.openrouter_api_key)
        return bool(self.openrouter_api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY"))

    def resolve_backend(self, requested: Optional[str] = None) -> Tuple[str, str]:
        wanted = (requested or self.backend or "auto").lower()
        if wanted not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}, got {wanted!r}")
        if wanted == "auto":
            if self.datalab_api_key and self.datalab_installed:
                return "datalab", "DATALAB_API_KEY set and datalab-python-sdk installed"
            if self.datalab_api_key and not self.datalab_installed:
                return "local", "DATALAB_API_KEY is set but datalab-python-sdk is not installed"
            return "local", "no DATALAB_API_KEY -> pypdf + rule-based matching"
        if wanted == "datalab" and not self.datalab_api_key:
            raise RuntimeError("backend=datalab needs DATALAB_API_KEY")
        return wanted, "requested explicitly"

    def resolve_mode(self, requested: Optional[str] = None) -> Tuple[str, str]:
        wanted = (requested or self.mode or "auto").lower()
        if wanted not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {wanted!r}")
        if wanted == "offline":
            return "offline", "requested explicitly"
        if not self.crewai_installed:
            if wanted == "crewai":
                raise RuntimeError("mode=crewai needs CrewAI: pip install -r requirements-real.txt")
            return "offline", "CrewAI is not installed"
        if not self.llm_key_available:
            if wanted == "crewai":
                raise RuntimeError(f"mode=crewai needs an API key for model {self.model!r} (e.g. OPENROUTER_API_KEY)")
            return "offline", f"no API key for model {self.model!r}"
        return "crewai", "CrewAI installed and LLM key available"

    def llm_kwargs(self) -> Dict[str, object]:
        """Keyword arguments for ``crewai.LLM``."""
        kwargs: Dict[str, object] = {"model": self.model}
        if self.model.startswith("openrouter/") and self.openrouter_api_key:
            kwargs["api_key"] = self.openrouter_api_key
        kwargs.update(self.extra_llm_kwargs)
        return kwargs
