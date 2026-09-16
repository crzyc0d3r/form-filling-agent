"""Streamlit UI: pick a schema, upload a source document and a blank form, run the agent.

    streamlit run app.py
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import streamlit as st

from form_filling_agent import Settings, inspect_fields, run_form_filling
from form_filling_agent.agents import PERSONAS, TASKS, prompt_inputs, render
from form_filling_agent.config import BACKENDS, MODES
from form_filling_agent.schemas import FormSchema

ROOT = Path(__file__).resolve().parent
SCHEMA_DIR = ROOT / "schemas"

st.set_page_config(page_title="Form Automation Agent", page_icon="📄", layout="wide")


@st.cache_data(show_spinner=False)
def builtin_schemas() -> dict:
    out = {}
    for path in sorted(SCHEMA_DIR.glob("*.y*ml")):
        try:
            schema = FormSchema.from_yaml(path)
            out[schema.title] = str(path)
        except Exception as exc:  # noqa: BLE001 - show broken schemas instead of hiding them
            out[f"{path.name} (invalid: {exc})"] = str(path)
    return out


def save_upload(upload, folder: Path, fallback_name: str) -> Path:
    target = folder / (upload.name or fallback_name)
    target.write_bytes(upload.getbuffer())
    return target


# --------------------------------------------------------------------------------------
# sidebar
# --------------------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Form Schema")
    schemas = builtin_schemas()
    choice = st.selectbox("Select Form Type", list(schemas), help="Schemas live in schemas/*.yaml")
    custom_schema = st.file_uploader("Or upload custom schema (YAML)", type=["yaml", "yml", "json"])
    schema_text = custom_schema.getvalue().decode("utf-8") if custom_schema else Path(schemas[choice]).read_text(encoding="utf-8")
    schema_suffix = Path(custom_schema.name).suffix if custom_schema else Path(schemas[choice]).suffix
    schema_error = None
    try:
        schema = FormSchema.from_text(schema_text, suffix=schema_suffix)
    except Exception as exc:  # noqa: BLE001
        schema, schema_error = None, str(exc)
    with st.expander("Schema Details"):
        if schema_error:
            st.error(schema_error)
        elif schema:
            st.markdown(f"**{schema.title}**  \n{schema.context}")
            st.code(schema.field_instructions(), language="markdown")

    st.header("📄 Documents")
    source_upload = st.file_uploader("Source document (PDF / markdown / text)", type=["pdf", "md", "txt", "png", "jpg", "jpeg"])
    st.header("📋 Blank Form")
    form_upload = st.file_uploader("Upload blank form (PDF)", type=["pdf"])

    st.header("🔧 Engine")
    mode = st.selectbox("Mode", MODES, index=0, help="auto picks the CrewAI agents when CrewAI + an LLM key are available")
    backend = st.selectbox("Backend", BACKENDS, index=0, help="Datalab needs DATALAB_API_KEY; local = pypdf, native PDF fields only")
    use_samples = st.checkbox("Use bundled samples when nothing is uploaded", value=True)
    run = st.button("🚀 Run Agent", type="primary", use_container_width=True)

# --------------------------------------------------------------------------------------
# main pane
# --------------------------------------------------------------------------------------
st.title("📄 Form Automation Agent")
st.caption("Document conversion → schema-guided structuring → semantic field matching → completed PDF")

settings = Settings.from_env()
try:
    resolved_mode, mode_reason = settings.resolve_mode(mode)
except RuntimeError as exc:
    resolved_mode, mode_reason = "unavailable", str(exc)
try:
    resolved_backend, backend_reason = settings.resolve_backend(backend)
except RuntimeError as exc:
    resolved_backend, backend_reason = "unavailable", str(exc)

if schema:
    st.info(
        f"Ready to fill **{schema.title}**. Upload your source document and blank form in the sidebar, "
        f"then click **Run Agent**.  \nEngine: `{resolved_mode}` mode ({mode_reason}) · `{resolved_backend}` backend ({backend_reason})."
    )
    with st.expander("Agents & prompts for this schema"):
        inputs = prompt_inputs(schema)
        for key, persona in PERSONAS.items():
            st.markdown(f"**{render(persona.role, **inputs)}** — {render(persona.goal, **inputs)}")
        for key, task in TASKS.items():
            st.markdown(f"- *{key}*: {render(task.description, **inputs)[:240]}…")

if run:
    if schema is None:
        st.error("Fix the schema first.")
        st.stop()
    workdir = Path(tempfile.mkdtemp(prefix="form_agent_"))
    if source_upload:
        source_path = save_upload(source_upload, workdir, "source.pdf")
    elif use_samples:
        source_path = ROOT / "samples" / "user-identity.pdf"
    else:
        st.error("Upload a source document.")
        st.stop()
    if form_upload:
        form_path = save_upload(form_upload, workdir, "form.pdf")
    elif use_samples:
        form_path = ROOT / "samples" / f"f{schema.form_type}-blank.pdf"
        if not form_path.is_file():
            st.error(f"No bundled blank form for schema {schema.form_type!r}; upload one.")
            st.stop()
    else:
        st.error("Upload a blank form.")
        st.stop()
    output_path = workdir / f"{form_path.stem}_completed.pdf"

    status = st.status("Running the workflow…", expanded=True)

    def progress(step: str, message: str) -> None:
        status.write(f"**{step}** — {message}")

    try:
        result = run_form_filling(str(source_path), str(form_path), schema, str(output_path),
                                  mode=mode, backend=backend, settings=settings, progress=progress)
    except Exception as exc:  # noqa: BLE001
        status.update(label="Failed", state="error")
        st.exception(exc)
        st.stop()
    status.update(label=f"Done — {result['status']} ({result.get('mode')} mode, {result.get('backend')} backend)", state="complete")

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Structured field data")
        rows = [{"field": k, "value": v["value"], "description": v["description"]} for k, v in result["form_data"].items()]
        st.dataframe(rows, use_container_width=True, hide_index=True)
        st.write("**Filled:** " + (", ".join(result["fields_filled"]) or "—"))
        st.write("**Not found:** " + (", ".join(result["fields_not_found"]) or "—"))
        if result.get("fallbacks"):
            st.warning("Fallbacks used: " + "; ".join(result["fallbacks"]))
    with right:
        st.subheader("Completed form")
        out_file = Path(result["output_path"])
        if out_file.is_file():
            st.download_button("⬇️ Download completed PDF", out_file.read_bytes(), file_name=out_file.name, mime="application/pdf")
            if out_file.suffix.lower() == ".pdf":
                values = {f.name: f.value for f in inspect_fields(str(out_file)) if f.value and f.value != "/Off"}
                st.json(values, expanded=False)
        with st.expander("Extracted document text"):
            st.code(result.get("document_markdown", ""), language="markdown")
        with st.expander("Raw result"):
            st.code(json.dumps({k: v for k, v in result.items() if k != "document_markdown"}, indent=2), language="json")
