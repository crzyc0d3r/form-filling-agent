# form-filling-agent

Point it at an identity document and a blank PDF form, and it fills the form: OCR/text
conversion, schema-guided structuring, semantic field matching, completed PDF out.

Two interchangeable engines and two interchangeable backends, all behind one call:

|  | offline (default) | cloud / agentic |
| --- | --- | --- |
| **Engine** | deterministic 4-step pipeline | three [CrewAI](https://www.crewai.com/) agents in a `Flow` |
| **Document → text** | `pypdf` text extraction | [Datalab](https://documentation.datalab.to/docs/welcome/sdk/conversion) document conversion (real OCR) |
| **Data → filled PDF** | `pypdf` AcroForm writer + local semantic matcher | [Datalab form filling](https://documentation.datalab.to/docs/recipes/form-filling/form-filling-api-overview) |
| **Needs** | nothing but Python | `DATALAB_API_KEY`, an LLM key |

## Why

Filling tax and onboarding forms by hand is slow and error-prone, and the naive automation
("regex the PDF") breaks on the two hard parts:

1. **The source document is unstructured.** A scanned ID or intake sheet is a picture of
   `label: value` pairs, not a database row.
2. **PDF field names are meaningless.** Real government forms name their fields `f1_09`,
   `c1_1`, `topmostSubform[0].Page1[0].f1_02[0]`. You cannot map `ssn` to `f1_09` by name —
   but the field's *tooltip* says "Part I. Box 1. Social security number, first 3 digits",
   and that is matchable.

So every field in this project carries a **description** all the way through the pipeline.
The description is what the local matcher scores against the PDF tooltip, what the Datalab
API uses for semantic matching, and what the LLM agent is told to fill. One schema file
drives extraction, matching and prompting at once.

The whole thing runs with **no API keys, no network and no model** — the offline path is not
a mock, it is a working implementation whose output is byte-identical in structure to the
cloud path, which makes the project testable and lets you diff the two.

## Code map

| File | Responsibility |
| --- | --- |
| `form_filling_agent/schemas.py` | The data model: `FieldSpec`/`FormSchema` (a form definition loaded from YAML — key, description, extraction hints), `FieldValue`/`FormData` (the `{key: {value, description}}` payload), `FlowState` (state passed between steps). `build_pydantic_form_model()` builds a per-schema pydantic model so LLM output can be validated against the real field keys. |
| `form_filling_agent/documents.py` | Document → markdown. `LocalConverter` (pypdf, text PDFs and `.md`/`.txt`) and `DatalabConverter` (OCR, handwriting, scans) behind one `convert()` protocol; `get_converter("auto")` picks one. |
| `form_filling_agent/extract.py` | The deterministic transformer: parses `label: value` pairs out of markdown (colon lines, bold/bulleted lines, two-column tables, label-then-next-line OCR layouts), then resolves each schema field by `sources` → `pattern` → `compose` → `derive` → `default`. Ships the `derive` transforms (`ssn_part`, `multiply`, `all_but_last`, `regex`, …) and returns a human-readable trace of how every field was resolved. |
| `form_filling_agent/fillers.py` | Structured data → filled PDF. `inspect_fields()` reads a PDF's AcroForm (name, type, tooltip, checkbox states); `match_score()` scores a data field against a PDF field by token overlap of key+description vs name+tooltip; `assign_fields()` does a greedy one-to-one assignment above a confidence threshold. `LocalAcroFormFiller` writes values with pypdf (ticking checkboxes via their real `/Yes` state), `DatalabFormFiller` calls the API. Both return a `FillResult` with `fields_filled` / `fields_not_found`. |
| `form_filling_agent/pipeline.py` | The four steps as plain functions — `initialize` → `extract_document_data` → `transform_to_form_data` → `fill_form` → `finalize` — with backends injected, plus `run_pipeline()`. No framework imports. |
| `form_filling_agent/agents.py` | Framework-neutral agent personas (role/goal/backstory) and task prompts for the three agents, with `{form_name}` / `{field_instructions}` placeholders filled from the schema. |
| `form_filling_agent/flow.py` | The agentic path: a CrewAI `Flow` whose steps mirror the pipeline exactly (`@start` / `@listen`, shared `state`). Scanner and filler agents get the tools; the transformer's answer is validated against the schema's pydantic model. Every step falls back to the deterministic implementation and records that in `result["fallbacks"]`, so a bad model answer degrades instead of crashing. |
| `form_filling_agent/tools.py` | The two CrewAI tools — `document_scanner` and `form_filler` — thin wrappers over the same backends the offline path uses, so both engines produce identical artifacts. |
| `form_filling_agent/config.py` | `Settings` from env/`.env`, plus `resolve_mode()` (offline vs crewai) and `resolve_backend()` (local vs datalab) with a human-readable reason for each choice. |
| `form_filling_agent/run.py` | `run_form_filling()` — the single entry point that resolves mode + backend and dispatches. |
| `form_filling_agent/cli.py` | `python -m form_filling_agent`: full run, `--extract-only` (stop after structuring), `--list-fields` (dump a PDF's fillable fields), `--show-values` (read the completed PDF back). |
| `schemas/w9.yaml`, `schemas/w4.yaml` | Two worked schemas: taxpayer identification (name, address, split SSN boxes, classification checkboxes) and withholding (name split across two boxes, filing-status checkboxes, dependent amounts computed with `multiply`). |
| `samples/make_samples.py` | Generates the demo inputs with reportlab: a source identity sheet (PDF + markdown) and two blank forms whose field *names* are opaque and whose *tooltips* are descriptive, exactly like real government PDFs. All data is fictional; the forms are simplified look-alikes, not official IRS forms. |
| `app.py` | Streamlit UI: pick/upload a schema, upload the documents, watch each step, inspect the structured data and download the result. |
| `tests/` | `test_schemas.py` (schema loading/validation, LLM-output normalisation), `test_extract.py` (label parsing, every transform, both schemas end-to-end), `test_fillers.py` (PDF introspection, match scoring, one-to-one assignment, real fill + read-back), `test_pipeline.py` (step-by-step state, full runs, CLI), `test_flow_crewai.py` (skipped unless CrewAI is installed). |
| `conftest.py` | Puts the package on `sys.path` and strips real credentials so tests never hit a paid API. |

## How the pieces fit together

```mermaid
flowchart TB
    subgraph inputs [Inputs]
        DOC[Source document<br/>ID / intake sheet]
        FORM[Blank PDF form<br/>opaque field names]
        SCHEMA[schemas/*.yaml<br/>key + description + hints]
    end

    DOC --> S2
    SCHEMA --> S3
    FORM --> S4

    subgraph flow [initialize → extract → transform → fill → finalize]
        S2["2 · extract_document_data<br/><i>Document Scanner</i>"] --> S3["3 · transform_to_form_data<br/><i>Form Data Transformer</i>"]
        S3 --> S4["4 · fill_form<br/><i>Form Filler</i>"]
    end

    S2 -. local .-> C1[pypdf text]
    S2 -. datalab .-> C2[OCR conversion]
    S3 -. offline .-> T1[rule-based resolver]
    S3 -. crewai .-> T2[LLM + pydantic validation]
    S4 -. local .-> F1[tooltip matching + pypdf]
    S4 -. datalab .-> F2[semantic field matching]

    S2 --> MD[markdown text]
    S3 --> FD["field data<br/>{key: value + description}"]
    S4 --> OUT[Completed PDF<br/>+ filled / not-found report]
```

The three stages map one-to-one onto the three agents: the **Document Scanner** owns step 2,
the **Form Data Transformer** owns step 3, the **Form Filler** owns step 4. Swapping engines
swaps *who decides*, never *what the stage is responsible for*.

## Run it

```bash
pip install -r requirements.txt
python samples/make_samples.py          # generate the demo document + blank forms

# fill a taxpayer-identification form from the sample ID sheet
python -m form_filling_agent \
    --document samples/user-identity.pdf \
    --form samples/fw9-blank.pdf \
    --schema schemas/w9.yaml \
    --out output/fw9_completed.pdf \
    --offline --show-values
```

```
status:     completed (offline mode, local backend)
output:     output/fw9_completed.pdf
filled:     name, individual_sole_proprietor, address, city_state_zip, ssn_1, ssn_2, ssn_3, date_signed
not found:  -
values read back from the completed PDF:
  f1_01                        'JOHN A SMITH'
  c1_1                         '/Yes'
  f1_06                        '5480 MOUNTAIN RIDGE WAY'
  f1_07                        'DAYTON, OH 45889'
  f1_09                        '123'
  f1_10                        '45'
  f1_11                        '6789'
  f1_15                        '09/09/2026'
```

Note what happened there without a single model call: `DAYTON, OH 45889` was *composed* from
three separate lines of the source document, the SSN was *split* across the form's three
boxes, the classification checkbox was ticked from free text, today's date was defaulted —
and every value landed in the right opaque field via its tooltip.

Other entry points:

```bash
python -m form_filling_agent --list-fields samples/fw9-blank.pdf     # what can this PDF hold?
python -m form_filling_agent --extract-only -d ... -s ... --offline  # just the structured data
python -m form_filling_agent -d samples/user-identity.md -f samples/fw4-blank.pdf \
    -s schemas/w4.yaml --offline --show-values                       # the other schema
streamlit run app.py                                                 # UI
pytest                                                               # tests
```

The sample PDFs are build artifacts, not committed files, so run `python samples/make_samples.py`
once after cloning — the tests use those same files as fixtures.

### Enabling the cloud / agentic path

```bash
pip install -r requirements-real.txt
cp .env.example .env     # then fill in the keys
python -m form_filling_agent -d ... -f ... -s ... --mode crewai --backend datalab
```

`--mode auto` (the default) uses the agents only when CrewAI **and** an LLM key are present,
and `--backend auto` uses Datalab only when `DATALAB_API_KEY` is set and the SDK is
installed; otherwise both fall back and tell you why. No key is ever read from a file in the
repo — see `.env.example` for the variable names.

## Writing a schema for your own form

```yaml
form_type: invoice
title: "Vendor invoice"
context: "Supplier invoice with billing address and totals."
fields:
  vendor_name:
    description: "Supplier name (box 1)"   # matched against the PDF field's tooltip
    sources: ["vendor", "supplier", "company name"]   # labels in the source document
    required: true
  city_state_zip:
    description: "City, state and ZIP (box 3)"
    compose: "{city}, {state} {zip}"       # build from other labels when absent
  total_due:
    description: "Total amount due"
    pattern: "Total\\s+due[:\\s]+\\$?([0-9.,]+)"   # regex over the whole document
  vat:
    description: "VAT at 20%"
    derive: {from: total_due, transform: multiply, by: 0.2}
  paid:
    description: "Paid in full checkbox"
    kind: checkbox
    match_any: ["paid", "settled"]
```

Run `--extract-only` while you iterate: it prints the resolution trace for every field
(`city_state_zip: 'DAYTON, OH 45889' via compose`, `ein_1: not found`) so you can see which
hint fired and which is missing.

## Limits worth knowing

- The **local filler only works on PDFs with real AcroForm fields.** Flat or scanned forms
  need the Datalab backend, which detects visual field locations; the local backend raises a
  clear error rather than silently producing an empty file.
- The **local converter does no OCR.** A scanned image PDF has no extractable text and will
  raise, pointing you at the Datalab backend.
- Checkboxes are only ticked, never unticked — a field the transformer leaves out is simply
  not touched, so a partially pre-filled form is never clobbered.
- Datalab deletes results from its servers one hour after processing; nothing in this repo
  stores documents anywhere but the paths you pass in.

## Built on

- [Datalab](https://www.datalab.to/) — document conversion and form-filling APIs
  ([conversion docs](https://documentation.datalab.to/docs/welcome/sdk/conversion),
  [form-filling docs](https://documentation.datalab.to/docs/recipes/form-filling/form-filling-api-overview)).
  Their OCR models are open source: [datalab-to/chandra](https://github.com/datalab-to/chandra).
- [CrewAI](https://github.com/crewAIInc/crewAI) — multi-agent orchestration (`Flow`, `Agent`, `Task`, `BaseTool`).
- [pypdf](https://github.com/py-pdf/pypdf) — AcroForm reading and writing.
- [reportlab](https://www.reportlab.com/) — generating the sample forms.
