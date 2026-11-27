"""CLI entrypoint for agreement metadata extraction and dataset inventory."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agreement_extractor.config import (
    REQUIRED_CSV_COLUMNS,
    Settings,
    inventory_dataset,
    list_supported_documents,
)
from agreement_extractor.extractor import extract_from_file
from agreement_extractor.llm import LLMProvider, build_provider
from agreement_extractor.prompts import PromptStyle
from agreement_extractor.schemas import ExtractionResult


def run_extraction_batch(
    input_path: str | Path,
    output_csv: str | Path,
    *,
    report_path: str | Path | None = None,
    settings: Settings | None = None,
    provider: LLMProvider | None = None,
    prompt_style: PromptStyle = "few_shot",
) -> tuple[list[ExtractionResult], Path, Path]:
    """Run metadata extraction on a document file or directory without accessing any labels."""
    cfg = settings or Settings()
    active_provider = provider or build_provider(cfg)

    src = Path(input_path)
    if src.is_file():
        doc_paths = [src]
    elif src.is_dir():
        doc_paths = list_supported_documents(src)
    else:
        raise FileNotFoundError(f"Input path does not exist: {src}")

    results: list[ExtractionResult] = []
    seen_ids: set[str] = set()
    for doc_path in doc_paths:
        res = extract_from_file(
            doc_path,
            settings=cfg,
            provider=active_provider,
            prompt_style=prompt_style,
        )
        if res.document_id in seen_ids:
            raise ValueError(f"Duplicate document ID encountered: {res.document_id}")
        seen_ids.add(res.document_id)
        results.append(res)

    results.sort(key=lambda r: r.document_id)

    csv_out = Path(output_csv)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(REQUIRED_CSV_COLUMNS),
            quoting=csv.QUOTE_MINIMAL,
        )
        writer.writeheader()
        for res in results:
            writer.writerow(res.metadata.to_csv_row(res.document_id))

    resolved_report = (
        Path(report_path)
        if report_path is not None
        else csv_out.parent / "run_metadata.json"
    )
    resolved_report.parent.mkdir(parents=True, exist_ok=True)
    report_payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_path": str(src),
        "output_csv": str(csv_out),
        "provider": active_provider.provider_name,
        "model": active_provider.model_name,
        "prompt_style": prompt_style,
        "document_count": len(results),
        "success_count": sum(1 for r in results if r.evidence.status == "success"),
        "failed_count": sum(1 for r in results if r.evidence.status == "failed"),
        "documents": [
            {
                "document_id": r.document_id,
                "filename": r.filename,
                "status": r.evidence.status,
                "attempts": r.evidence.attempts,
                "ocr_used": r.evidence.ocr_used,
                "flags": r.evidence.flags,
                "warnings": r.evidence.warnings,
                "error": r.evidence.error,
            }
            for r in results
        ],
    }
    resolved_report.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    return results, csv_out, resolved_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agreement-extractor",
        description="AI document metadata extraction CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract_cmd = subparsers.add_parser(
        "extract", help="Extract metadata from PNG/DOCX documents to CSV."
    )
    extract_cmd.add_argument("--input", required=True, help="Input file or directory.")
    extract_cmd.add_argument("--output", required=True, help="Output predictions CSV path.")
    extract_cmd.add_argument(
        "--report",
        required=False,
        default=None,
        help="Optional run metadata/error report JSON path.",
    )
    extract_cmd.add_argument(
        "--provider",
        choices=["groq", "mock"],
        default=None,
        help="Override extraction provider from environment.",
    )
    extract_cmd.add_argument("--model", default=None, help="Override model name.")
    extract_cmd.add_argument(
        "--prompt-style",
        choices=["zero_shot", "few_shot"],
        default="few_shot",
        help="Prompting strategy.",
    )

    inv_cmd = subparsers.add_parser(
        "inventory", help="Inventory documents and ground-truth CSV rows."
    )
    inv_cmd.add_argument("--docs", required=True, help="Directory of documents.")
    inv_cmd.add_argument("--labels", required=True, help="Ground-truth CSV path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "inventory":
        inv = inventory_dataset(args.docs, args.labels)
        print(
            json.dumps(
                {
                    "file_count": len(inv.files),
                    "csv_count": len(inv.csv_ids),
                    "matched_ids": inv.matched_ids,
                    "files_without_labels": inv.files_without_labels,
                    "labels_without_files": inv.labels_without_files,
                    "duplicate_file_ids": inv.duplicate_file_ids,
                    "duplicate_csv_ids": inv.duplicate_csv_ids,
                    "unsupported_files": inv.unsupported_files,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "extract":
        settings = Settings()
        updates: dict[str, Any] = {}
        if args.provider is not None:
            updates["extraction_provider"] = args.provider
        if args.model is not None:
            updates["groq_model"] = args.model
        if updates:
            settings = settings.model_copy(update=updates)

        run_extraction_batch(
            input_path=args.input,
            output_csv=args.output,
            report_path=args.report,
            settings=settings,
            prompt_style=args.prompt_style,
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
