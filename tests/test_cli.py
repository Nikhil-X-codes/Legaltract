"""Phase 5 tests for CLI batch extraction, CSV headers, quoting, and failure rows."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import docx

from agreement_extractor.cli import run_extraction_batch
from agreement_extractor.config import REQUIRED_CSV_COLUMNS
from agreement_extractor.llm import LLMProviderError, MockLLMProvider


def _write_docx(path: Path, text: str) -> None:
    doc = docx.Document()
    doc.add_paragraph(text)
    doc.save(path)


def test_cli_batch_writes_exact_headers_quotes_commas_and_preserves_failed_rows(
    tmp_path: Path,
) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    _write_docx(docs_dir / "100-First.pdf.docx", "Rent is 6500.")
    _write_docx(docs_dir / "200-Second.docx", "Rent is 8000.")

    out_csv = tmp_path / "outputs" / "predictions.csv"
    out_report = tmp_path / "outputs" / "run_metadata.json"

    provider = MockLLMProvider(
        [
            json.dumps(
                {
                    "agreement_value": 6500,
                    "agreement_start_date": "20.05.2007",
                    "agreement_end_date": "20.05.2008",
                    "renewal_notice_days": 15,
                    "party_one": "Antonio Levy S. Ingles, Jr. and/or Mary Rose C. Ingles",
                    "party_two": "GERALDINE Q. GALINATO",
                }
            ),
            LLMProviderError("Model timeout"),
        ]
    )

    results, csv_path, report_path = run_extraction_batch(
        docs_dir,
        out_csv,
        report_path=out_report,
        provider=provider,
    )

    assert len(results) == 2
    assert csv_path.exists()
    assert report_path.exists()

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))

    assert rows[0] == list(REQUIRED_CSV_COLUMNS)
    assert rows[1] == [
        "100-First",
        "6500",
        "20.05.2007",
        "20.05.2008",
        "15",
        "Antonio Levy S. Ingles, Jr. and/or Mary Rose C. Ingles",
        "GERALDINE Q. GALINATO",
    ]
    # Failed document still emits one row with blank metadata fields
    assert rows[2] == ["200-Second", "", "", "", "", "", ""]

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["document_count"] == 2
    assert report["success_count"] == 1
    assert report["failed_count"] == 1
    assert report["documents"][1]["error"] == "Model timeout"
