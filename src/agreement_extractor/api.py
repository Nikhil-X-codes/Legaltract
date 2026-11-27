"""Optional FastAPI REST service for agreement metadata extraction."""

from __future__ import annotations

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.responses import HTMLResponse

from agreement_extractor.config import Settings, extract_document_id, get_settings
from agreement_extractor.extractor import extract_metadata_from_content
from agreement_extractor.llm import LLMProvider, build_provider
from agreement_extractor.readers import (
    CorruptDocumentError,
    EmptyDocumentError,
    OcrUnavailableError,
    UnsupportedDocumentError,
    read_document_bytes,
)
from agreement_extractor.schemas import ExtractionResult


def create_app(
    *,
    settings: Settings | None = None,
    provider: LLMProvider | None = None,
) -> FastAPI:
    """Build the FastAPI application with configurable settings and provider."""
    cfg = settings or get_settings()
    app = FastAPI(
        title="Agreement Metadata Extractor API",
        version="0.1.0",
        description="Extracts six metadata fields from PNG scans and DOCX rental agreements.",
    )
    app.state.settings = cfg
    app.state.provider = provider

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> str:
        return _INDEX_HTML

    @app.get("/health")
    def health(request: Request) -> dict[str, object]:
        active_settings: Settings = request.app.state.settings
        active_provider: LLMProvider | None = request.app.state.provider
        return {
            "status": "ok",
            "provider": (
                active_provider.provider_name
                if active_provider is not None
                else active_settings.extraction_provider
            ),
            "model": (
                active_provider.model_name
                if active_provider is not None
                else active_settings.groq_model
            ),
            "max_upload_bytes": active_settings.max_upload_bytes,
        }

    @app.post("/extract", response_model=ExtractionResult)
    async def extract_endpoint(
        request: Request,
        file: UploadFile = File(...),
    ) -> ExtractionResult:
        active_settings: Settings = request.app.state.settings
        filename = (file.filename or "").strip()
        if not filename:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file must include a non-empty filename.",
            )

        try:
            extract_document_id(filename)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=str(exc),
            ) from exc

        try:
            data = await file.read()
        finally:
            await file.close()

        if not data:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty (0 bytes).",
            )
        if len(data) > active_settings.max_upload_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=(
                    f"Uploaded file exceeds maximum allowed size "
                    f"({len(data)} > {active_settings.max_upload_bytes} bytes)."
                ),
            )

        try:
            content = read_document_bytes(
                data,
                filename,
                settings=active_settings,
                max_bytes=active_settings.max_upload_bytes,
            )
        except UnsupportedDocumentError as exc:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=str(exc),
            ) from exc
        except OcrUnavailableError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except (CorruptDocumentError, EmptyDocumentError) as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

        active_provider: LLMProvider | None = request.app.state.provider
        if active_provider is None:
            try:
                active_provider = build_provider(active_settings)
            except Exception as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=str(exc),
                ) from exc

        result = extract_metadata_from_content(content, active_provider)
        if result.evidence.status == "failed":
            err_msg = result.evidence.error or "Extraction failed."
            if "Malformed model output" in err_msg:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                    detail=err_msg,
                )
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=err_msg,
            )

        return result

    return app


_INDEX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Agreement Metadata Extractor</title>
  <style>
    :root {
      --bg: #f7f7f5;
      --surface: #ffffff;
      --border: #e2e2dd;
      --text: #18181b;
      --muted: #636369;
      --accent: #18181b;
      --error-bg: #fef2f2;
      --error-border: #fecaca;
      --error-text: #991b1b;
      --warn-bg: #fffbeb;
      --warn-border: #fde68a;
      --warn-text: #92400e;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 40px 20px;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      line-height: 1.5;
    }
    main {
      max-width: 720px;
      margin: 0 auto;
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 16px;
      margin-bottom: 24px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 16px;
    }
    h1 {
      font-size: 20px;
      font-weight: 600;
      margin: 0;
      letter-spacing: -0.01em;
    }
    .status-line {
      font-size: 13px;
      color: var(--muted);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    }
    .card {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 20px;
      margin-bottom: 16px;
    }
    .dropzone {
      display: block;
      width: 100%;
      border: 1.5px dashed #c4c4be;
      border-radius: 8px;
      padding: 28px 20px;
      text-align: center;
      cursor: pointer;
      background: #fafaf8;
      transition: border-color 0.15s ease, background-color 0.15s ease;
    }
    .dropzone.dragover {
      border-color: var(--accent);
      background: #f2f2ef;
    }
    .dropzone input[type="file"] {
      display: none;
    }
    .file-label {
      font-size: 14px;
      font-weight: 500;
      display: block;
    }
    .file-hint {
      font-size: 13px;
      color: var(--muted);
      margin-top: 4px;
    }
    .actions {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-top: 16px;
      gap: 12px;
    }
    .selected-name {
      font-size: 13px;
      color: var(--muted);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    button {
      background: var(--accent);
      color: #ffffff;
      border: 0;
      border-radius: 5px;
      padding: 9px 16px;
      font-size: 14px;
      font-weight: 500;
      cursor: pointer;
    }
    button:disabled {
      opacity: 0.45;
      cursor: not-allowed;
    }
    .alert {
      padding: 12px 14px;
      border-radius: 6px;
      font-size: 14px;
      margin-bottom: 16px;
      border: 1px solid;
    }
    .alert-error {
      background: var(--error-bg);
      border-color: var(--error-border);
      color: var(--error-text);
    }
    .alert-warn {
      background: var(--warn-bg);
      border-color: var(--warn-border);
      color: var(--warn-text);
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }
    th, td {
      text-align: left;
      padding: 10px 8px;
      border-bottom: 1px solid var(--border);
      vertical-align: top;
    }
    th {
      width: 38%;
      color: var(--muted);
      font-weight: 500;
    }
    tr:last-child th, tr:last-child td {
      border-bottom: 0;
    }
    .empty-val {
      color: var(--muted);
      font-style: italic;
    }
    details {
      margin-top: 14px;
      font-size: 13px;
    }
    summary {
      cursor: pointer;
      color: var(--muted);
    }
    pre {
      background: #f4f4f2;
      padding: 12px;
      border-radius: 5px;
      overflow-x: auto;
      font-size: 12px;
      margin: 8px 0 0;
    }
    .card-title {
      font-size: 13px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
      margin: 0 0 12px 0;
    }
    .hidden { display: none; }
  </style>
</head>
<body>
  <main>
    <header>
      <h1>Agreement Metadata Extractor</h1>
      <div id="health" class="status-line">Checking status...</div>
    </header>

    <section class="card">
      <form id="extract-form">
        <label id="dropzone" class="dropzone" for="file-input">
          <input id="file-input" type="file" accept=".png,.docx" />
          <span class="file-label">Choose a rental agreement (.png or .docx) or drop it here</span>
          <span class="file-hint">Extracts value, start/end dates, renewal notice, and contracting parties.</span>
        </label>
        <div class="actions">
          <span id="selected-name" class="selected-name">No file selected</span>
          <button id="submit-btn" type="submit" disabled>Extract Metadata</button>
        </div>
      </form>
    </section>

    <div id="error-box" class="alert alert-error hidden"></div>
    <div id="warn-box" class="alert alert-warn hidden"></div>

    <section id="result-card" class="card hidden">
      <h2 class="card-title">Extracted Metadata</h2>
      <table>
        <tbody id="result-body"></tbody>
      </table>
      <details>
        <summary>Raw JSON response</summary>
        <pre id="raw-json"></pre>
      </details>
    </section>
  </main>

  <script>
    const healthEl = document.getElementById("health");
    const form = document.getElementById("extract-form");
    const fileInput = document.getElementById("file-input");
    const dropzone = document.getElementById("dropzone");
    const selectedName = document.getElementById("selected-name");
    const submitBtn = document.getElementById("submit-btn");
    const errorBox = document.getElementById("error-box");
    const warnBox = document.getElementById("warn-box");
    const resultCard = document.getElementById("result-card");
    const resultBody = document.getElementById("result-body");
    const rawJson = document.getElementById("raw-json");

    const FIELD_LABELS = [
      ["agreement_value", "Agreement Value"],
      ["agreement_start_date", "Agreement Start Date"],
      ["agreement_end_date", "Agreement End Date"],
      ["renewal_notice_days", "Renewal Notice (Days)"],
      ["party_one", "Party One"],
      ["party_two", "Party Two"],
    ];

    fetch("/health")
      .then((r) => r.json())
      .then((d) => { healthEl.textContent = d.status === "ok" ? "Service Ready" : "Unavailable"; })
      .catch(() => { healthEl.textContent = "Service Unavailable"; });

    function setFile(file) {
      if (!file) {
        selectedName.textContent = "No file selected";
        submitBtn.disabled = true;
        return;
      }
      selectedName.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
      submitBtn.disabled = false;
    }

    fileInput.addEventListener("change", () => setFile(fileInput.files[0]));

    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      if (e.dataTransfer.files.length > 0) {
        fileInput.files = e.dataTransfer.files;
        setFile(fileInput.files[0]);
      }
    });

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const file = fileInput.files[0];
      if (!file) return;

      errorBox.classList.add("hidden");
      warnBox.classList.add("hidden");
      resultCard.classList.add("hidden");
      submitBtn.disabled = true;
      submitBtn.textContent = "Extracting...";

      const body = new FormData();
      body.append("file", file);

      try {
        const resp = await fetch("/extract", { method: "POST", body });
        const payload = await resp.json();
        if (!resp.ok) {
          errorBox.textContent = payload.detail || `Request failed (${resp.status})`;
          errorBox.classList.remove("hidden");
          return;
        }

        resultBody.innerHTML = "";
        for (const [key, label] of FIELD_LABELS) {
          const tr = document.createElement("tr");
          const th = document.createElement("th");
          const td = document.createElement("td");
          th.textContent = label;
          const val = payload.metadata[key];
          if (val === null || val === undefined || val === "") {
            td.textContent = "Not found";
            td.className = "empty-val";
          } else {
            td.textContent = String(val);
          }
          tr.appendChild(th);
          tr.appendChild(td);
          resultBody.appendChild(tr);
        }

        const notes = [...(payload.evidence.flags || [])];
        if (notes.length > 0) {
          warnBox.textContent = notes.join(" | ");
          warnBox.classList.remove("hidden");
        }

        rawJson.textContent = JSON.stringify(payload, null, 2);
        resultCard.classList.remove("hidden");
      } catch (err) {
        errorBox.textContent = `Network error: ${err.message}`;
        errorBox.classList.remove("hidden");
      } finally {
        submitBtn.disabled = false;
        submitBtn.textContent = "Extract Metadata";
      }
    });
  </script>
</body>
</html>
"""


app = create_app()
