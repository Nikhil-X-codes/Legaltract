# Assignment 1 — AI Document Metadata Extraction

An end-to-end Python system for extracting six structured metadata fields from rental agreements in **PNG** (scanned image) and **DOCX** formats, independent of document template, using OCR + ordered document parsing + **Groq LLM** semantic extraction + **Pydantic** validation, exposed via both a CLI and a **FastAPI** web service.

---

## 1. Problem Statement

Given rental agreement documents (`.png` scans or `.docx` / `.pdf.docx` files), extract six metadata fields without regex, static conditions, or rule-based extraction heuristics:

- `Aggrement Value` — numeric recurring monthly rent (excluding security deposits or totals)
- `Aggrement Start Date` — effective tenancy start date (`DD.MM.YYYY`)
- `Aggrement End Date` — effective tenancy end date (`DD.MM.YYYY`)
- `Renewal Notice (Days)` — renewal or termination notice period in integer days
- `Party One` — first contracting party (Landlord / Lessor / Owner)
- `Party Two` — second contracting party (Tenant / Lessee / Resident)

The evaluation metric is **per-field exact-match recall**:

$$\text{Recall} = \frac{\text{True}}{\text{True} + \text{False}}$$

---

## 2. Solution Approach & Architecture

1. **Template-Agnostic Document Ingestion (`readers.py`)**:
   - **PNG Scans**: Applies EXIF orientation correction, grayscale conversion, and conservative autocontrast via Pillow, then extracts text using **Tesseract OCR** (with automatic `rapidocr-onnxruntime` fallback when the system Tesseract binary is unavailable).
   - **DOCX Files**: Iterates `word/document.xml` body blocks (`CT_P` paragraphs and `CT_Tbl` tables) in exact reading order while deduplicating merged table cells, and falls back to OCR for image-only or minimal-text DOCX files.
2. **Semantic AI Extraction (`prompts.py`, `llm.py`, `extractor.py`)**:
   - Wraps extracted document text in `<<<UNTRUSTED_DOCUMENT_TEXT>>>` delimiters to isolate prompt-injection attempts as untrusted data.
   - Uses **Groq** (`temperature=0`, `response_format={"type": "json_object"}`) with training-only few-shot demonstrations (strictly excluding the test-overlapping ID `24158401-Rental-Agreement`).
   - Validates responses against the six-field `AgreementMetadata` Pydantic schema, allowing at most **one bounded repair retry** on malformed JSON/schema errors and **zero regex fallback** on provider failure.
   - Flags impossible calendar dates (e.g., `31.11.2009`) in diagnostic metadata without silently altering source values.
3. **Interfaces (`cli.py`, `evaluate.py`, `api.py`)**:
   - **CLI** for dataset inventory and label-free batch prediction export (`outputs/predictions.csv` + `outputs/run_metadata.json`).
   - **Evaluator** for strict exact-match per-field recall (`outputs/metrics.json`), whitespace-normalized diagnostic recall, and held-out-only subset reporting.
   - **FastAPI Service** (`GET /`, `GET /health`, `POST /extract`) with a minimal web UI, upload size limits, and `400`/`413`/`415`/`422`/`503` error handling.

```
Document Input (PNG / DOCX)
   ├── PNG  ──► Pillow (EXIF, grayscale, autocontrast) + OCR (Tesseract / RapidOCR)
   └── DOCX ──► python-docx ordered body parser (paragraphs + tables, OCR fallback)
          │
          ▼
   Document Text (untrusted-data delimiters)
          │
          ▼
   AI Extraction Engine (Groq LLM + Prompt Engineering + Training-Only Few-Shot)
          │   - temperature = 0, JSON object output, HTTP 429/503 backoff
          ▼
   Pydantic Validation (AgreementMetadata + 1 bounded retry + raw date flagging)
          │
          ├──► CLI Batch Export (`outputs/predictions.csv` + `outputs/run_metadata.json`)
          ├──► Evaluation Engine (`outputs/metrics.json` — official exact-match recall)
          └──► FastAPI REST API + Web UI (`GET /`, `GET /health`, `POST /extract`)
```

---

## 3. Project Structure

```
Assignment 1/
├── README.md
├── pyproject.toml
├── .env.example
├── data/
│   ├── train/
│   ├── test/
│   ├── train.csv
│   └── test.csv
├── src/
│   └── agreement_extractor/
│       ├── __init__.py
│       ├── config.py       # Settings, CSV schema constants, ID & dataset inventory
│       ├── schemas.py      # Pydantic AgreementMetadata, ExtractionResult, CSV serialization
│       ├── readers.py      # PNG (Tesseract / RapidOCR) and DOCX ordered readers
│       ├── llm.py          # LLMProvider interface, GroqProvider, MockLLMProvider
│       ├── prompts.py      # Zero-shot / few-shot prompts & untrusted-data delimiters
│       ├── extractor.py    # Extraction orchestration, schema validation, bounded retry
│       ├── cli.py          # Batch extraction & inventory CLI
│       ├── evaluate.py     # Official per-field exact-match recall evaluator
│       └── api.py          # FastAPI REST service & web UI
├── tests/
│   ├── test_api.py
│   ├── test_cli.py
│   ├── test_evaluate.py
│   ├── test_extraction.py
│   ├── test_phase1_smoke.py
│   └── test_readers.py
└── outputs/
    ├── predictions.csv
    ├── metrics.json
    └── run_metadata.json
```

---

## 4. Setup & Installation

### Python Environment
```powershell
cd "Assignment 1"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### OCR Setup (Tesseract + RapidOCR Fallback)
- **Windows**: Install Tesseract OCR (`winget install --id UB-Mannheim.TesseractOCR`) or set `TESSERACT_CMD` in `.env`.
- **Linux**: `sudo apt-get install tesseract-ocr`
- When the `tesseract` binary is not installed, `readers.py` automatically falls back to `rapidocr-onnxruntime==1.2.3` (`OCR_FALLBACK_ENGINE=auto`).

### Groq API Configuration
Copy `.env.example` to `.env` and add your Groq API key:
```ini
EXTRACTION_PROVIDER=groq
GROQ_API_KEY=gsk_your_key_here
GROQ_BASE_URL=https://api.groq.com/openai/v1
GROQ_MODEL=llama-3.3-70b-versatile
GROQ_TIMEOUT_SECONDS=60
```

---

## 5. Usage Commands

### Dataset Inventory
```powershell
.\.venv\Scripts\python.exe -m agreement_extractor.cli inventory --docs data/train --labels data/train.csv
```

### Batch Extraction (Test Set)
```powershell
.\.venv\Scripts\python.exe -m agreement_extractor.cli extract --input data/test --output outputs/predictions.csv --prompt-style few_shot
```

### Official Per-Field Recall Evaluation
```powershell
.\.venv\Scripts\python.exe -m agreement_extractor.evaluate --predictions outputs/predictions.csv --labels data/test.csv --output outputs/metrics.json
```

### FastAPI Service & Web UI
```powershell
.\.venv\Scripts\uvicorn.exe agreement_extractor.api:app --host 127.0.0.1 --port 8000
```
- **Web UI**: `http://127.0.0.1:8000/`
- **Swagger UI**: `http://127.0.0.1:8000/docs`
- **Health Check**: `http://127.0.0.1:8000/health`

Example `curl` request:
```bash
curl -X POST "http://127.0.0.1:8000/extract" -F "file=@data/test/228094620-Rental-Agreement.pdf.docx"
```

### Run Automated Tests
```powershell
.\.venv\Scripts\pytest.exe tests/ -v
```
Verified suite result: **27 passed in 57.78s** (covering smoke/inventory checks, PNG & DOCX readers, schema/retry/prompt-injection/Groq unit tests, CLI batch export, recall evaluator, and FastAPI endpoints).

---

## 6. Reproducibility, Predictions & Recall Results

- **Run Configuration**: `groq` / `qwen/qwen3.8-27b` (`temperature=0`, `response_format={"type": "json_object"}`), `few_shot` prompt, `rapidocr-onnxruntime==1.2.3` OCR fallback.
- **Phase 4 Development Evaluation (`data/train`, 9 matched documents, excluding `24158401`)**:
  - `zero_shot`: **38.89%** exact micro recall (`21/54`), **51.85%** trimmed (`30.56%` exact on 6 non-exemplar docs).
  - `few_shot`: **40.74%** exact micro recall (`22/54`), **53.70%** trimmed (`33.33%` exact on 6 non-exemplar docs). Selected `few_shot`.

### Test Set Predictions (`outputs/predictions.csv` — 4/4 succeeded, 0 failures)

| File Name | Aggrement Value | Aggrement Start Date | Aggrement End Date | Renewal Notice (Days) | Party One | Party Two |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `156155545-Rental-Agreement-Kns-Home` | `12000` | `15.12.2012` | `14.11.2013` | `30` | `V.K.NATARAJ` | `SRI VYSHNAVI DAIRY SPECIALITIES Private Ltd.` |
| `228094620-Rental-Agreement` | `15000` | `07.07.2013` | `06.06.2014` | `30` | `KAPIL MEHROTRA` | `B.Kishore` |
| `24158401-Rental-Agreement` | `12000` | `01.04.2008` | `31.03.2009` | `60` | `Hanumaiah` | `Vishal Bhardwaj` |
| `95980236-Rental-Agreement` | `9000` | `01.04.2010` | `28.02.2011` | `30` | `S.Sakunthala` | `V.V.Ravi Kian` |

### Official Per-Field Recall (`outputs/metrics.json`)

| Field | Official Exact Recall (4 docs) | Held-Out Only (3 docs, excl. `24158401`) | Diagnostic Trimmed-Normalized (4 docs) |
| :--- | :--- | :--- | :--- |
| `Aggrement Value` | **100.0%** (`4/4`) | `100.0%` (`3/3`) | `100.0%` (`4/4`) |
| `Aggrement Start Date` | **100.0%** (`4/4`) | `100.0%` (`3/3`) | `100.0%` (`4/4`) |
| `Aggrement End Date` | **75.0%** (`3/4`) | `66.67%` (`2/3`) | `75.0%` (`3/4`) |
| `Renewal Notice (Days)` | **100.0%** (`4/4`) | `100.0%` (`3/3`) | `100.0%` (`4/4`) |
| `Party One` | **0.0%** (`0/4`) | `0.0%` (`0/3`) | `100.0%` (`4/4`) |
| `Party Two` | **25.0%** (`1/4`) | `33.33%` (`1/3`) | `50.0%` (`2/4`) |
| **Overall Micro Recall** | **66.67%** (`16/24`) | **66.67%** (`12/18`) | **87.50%** (`21/24`) |

---

## 7. Dataset Notes & Limitations

- **Test-overlapping ID**: `24158401-Rental-Agreement` appears in both `train.csv` and `test.csv` (its file is in `data/test/`). It is strictly excluded from all training examples and prompt tuning; `evaluate.py` reports both the official 4-document score and a secondary 3-document held-out-only score.
- **Unlabeled training file**: `46239065-Standard-Rental-Agreement-Rental-With-Performance-Fee.docx` exists in `data/train/` with no corresponding row in `train.csv`.
- **Raw ground-truth anomalies preserved**:
  - Impossible calendar dates in `train.csv`: `31.11.2009`, `31.04.2011`, `31.02.2011`.
  - Missing `Renewal Notice (Days)` in `44737744-Maddireddy-Bhargava-Reddy-Rental-Agreement`.
  - Swapped label rows in `train.csv` between `54770958-Rental-Agreement` and `54945838-Rental-Agreement`.
  - Leading/trailing whitespace and stray punctuation in ground-truth party names (e.g., `"V.K.NATARAJ "`, `" KAPIL MEHROTRA "`, `".B.Kishore "` in `test.csv`), which causes exact-match party recall to be `0.0%`/`25.0%` while trimmed-normalized recall is `100.0%`/`50.0%`.
