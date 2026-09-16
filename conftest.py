"""pytest setup: make the package importable, keep the tests offline, and make
sure the sample PDFs exist.

The sample documents are generated, not committed (``samples/*.pdf`` is
gitignored), so a fresh checkout has none of them until
``python samples/make_samples.py`` has run. The session fixture below runs it
automatically when any of them is missing, which is what lets ``pytest`` work
on a clean clone.
"""
import os
import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Never let a developer's real credentials turn the tests into paid API calls.
for _key in ("DATALAB_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
    os.environ.pop(_key, None)
os.environ["FORM_AGENT_MODE"] = "offline"
os.environ["FORM_AGENT_BACKEND"] = "local"

SAMPLES = ROOT / "samples"
SAMPLE_FILES = ("user-identity.md", "user-identity.pdf", "fw9-blank.pdf", "fw4-blank.pdf")


@pytest.fixture(scope="session", autouse=True)
def sample_documents():
    """Generate the sample source document and blank forms if they are absent."""
    missing = [name for name in SAMPLE_FILES if not (SAMPLES / name).is_file()]
    if missing:
        try:
            from samples.make_samples import main as make_samples
        except ImportError as exc:  # reportlab not installed
            # Do not skip the whole session: the schema and extraction tests need
            # no PDFs. The PDF tests will fail with a clear FileNotFoundError.
            warnings.warn(
                f"sample documents {missing} are missing and cannot be generated ({exc}); "
                "run `pip install reportlab` and `python samples/make_samples.py`",
                stacklevel=1,
            )
            return SAMPLES
        make_samples(["make_samples.py", str(SAMPLES)])
    return SAMPLES
