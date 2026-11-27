"""Per-field exact-match recall evaluator and CLI."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from agreement_extractor.config import REQUIRED_CSV_COLUMNS, TEST_OVERLAPPING_ID

METADATA_FIELDS: tuple[str, ...] = tuple(REQUIRED_CSV_COLUMNS[1:])


class EvaluationError(ValueError):
    """Raised when prediction or label CSV files violate integrity constraints."""


def _load_csv_by_id(csv_path: Path, role: str) -> dict[str, dict[str, str]]:
    if not csv_path.exists() or not csv_path.is_file():
        raise FileNotFoundError(f"{role} CSV not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or list(reader.fieldnames) != list(REQUIRED_CSV_COLUMNS):
            raise EvaluationError(
                f"Invalid columns in {role} CSV {csv_path}: {reader.fieldnames} != {list(REQUIRED_CSV_COLUMNS)}"
            )
        rows_by_id: dict[str, dict[str, str]] = {}
        for row in reader:
            doc_id = row["File Name"]
            if not doc_id:
                raise EvaluationError(f"Empty 'File Name' encountered in {role} CSV {csv_path}")
            if doc_id in rows_by_id:
                raise EvaluationError(f"Duplicate 'File Name' in {role} CSV {csv_path}: {doc_id}")
            rows_by_id[doc_id] = {col: (row[col] if row[col] is not None else "") for col in REQUIRED_CSV_COLUMNS}
    return rows_by_id


def _normalize_whitespace(value: str) -> str:
    return " ".join(value.strip().split())


def _score_subset(
    label_ids: list[str],
    labels: dict[str, dict[str, str]],
    predictions: dict[str, dict[str, str]],
    *,
    normalized: bool = False,
) -> dict[str, Any]:
    total = len(label_ids)
    per_field: dict[str, dict[str, Any]] = {}
    total_true = 0

    for field in METADATA_FIELDS:
        true_count = 0
        for doc_id in label_ids:
            expected = labels[doc_id][field]
            if doc_id not in predictions:
                continue
            actual = predictions[doc_id][field]
            if normalized:
                matched = _normalize_whitespace(actual) == _normalize_whitespace(expected)
            else:
                matched = actual == expected
            if matched:
                true_count += 1
        false_count = total - true_count
        recall = (true_count / total) if total > 0 else 0.0
        total_true += true_count
        per_field[field] = {
            "true": true_count,
            "false": false_count,
            "total": total,
            "recall": round(recall, 6),
            "recall_pct": round(recall * 100.0, 2),
        }

    overall_total = total * len(METADATA_FIELDS)
    overall_recall = (total_true / overall_total) if overall_total > 0 else 0.0
    return {
        "total_documents": total,
        "per_field": per_field,
        "macro_recall": round(
            sum(v["recall"] for v in per_field.values()) / len(METADATA_FIELDS), 6
        )
        if METADATA_FIELDS
        else 0.0,
        "micro_recall": round(overall_recall, 6),
        "micro_true": total_true,
        "micro_total": overall_total,
    }


def evaluate_predictions(
    predictions_path: str | Path,
    labels_path: str | Path,
    *,
    exclude_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Compute official exact-match per-field recall plus diagnostic metrics."""
    preds = _load_csv_by_id(Path(predictions_path), role="predictions")
    labels = _load_csv_by_id(Path(labels_path), role="labels")

    extra_ids = sorted(set(preds) - set(labels))
    if extra_ids:
        raise EvaluationError(f"Predictions contain unexpected File Name IDs: {extra_ids}")

    missing_ids = sorted(set(labels) - set(preds))
    all_label_ids = sorted(labels.keys())
    if exclude_ids:
        all_label_ids = [doc_id for doc_id in all_label_ids if doc_id not in exclude_ids]

    official = _score_subset(all_label_ids, labels, preds, normalized=False)
    diagnostic_trimmed = _score_subset(all_label_ids, labels, preds, normalized=True)

    held_out_ids = [doc_id for doc_id in all_label_ids if doc_id != TEST_OVERLAPPING_ID]
    held_out_only = (
        _score_subset(held_out_ids, labels, preds, normalized=False)
        if len(held_out_ids) != len(all_label_ids)
        else None
    )

    empty_label_cells = [
        {"file_name": doc_id, "field": field}
        for doc_id in all_label_ids
        for field in METADATA_FIELDS
        if labels[doc_id][field] == ""
    ]

    per_doc_comparison: dict[str, dict[str, Any]] = {}
    for doc_id in all_label_ids:
        if doc_id not in preds:
            per_doc_comparison[doc_id] = {
                "missing_prediction": True,
                "fields": {
                    field: {
                        "expected": labels[doc_id][field],
                        "predicted": None,
                        "exact_match": False,
                    }
                    for field in METADATA_FIELDS
                },
            }
        else:
            per_doc_comparison[doc_id] = {
                "missing_prediction": False,
                "fields": {
                    field: {
                        "expected": labels[doc_id][field],
                        "predicted": preds[doc_id][field],
                        "exact_match": preds[doc_id][field] == labels[doc_id][field],
                    }
                    for field in METADATA_FIELDS
                },
            }

    return {
        "predictions_path": str(predictions_path),
        "labels_path": str(labels_path),
        "missing_prediction_ids": missing_ids,
        "empty_label_cells": empty_label_cells,
        "official_exact_match": official,
        "diagnostic_trimmed_normalized": diagnostic_trimmed,
        "secondary_held_out_excluding_overlap": held_out_only,
        "per_document": per_doc_comparison,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate predictions against ground-truth CSV.")
    parser.add_argument("--predictions", required=True, help="Path to predictions CSV.")
    parser.add_argument("--labels", required=True, help="Path to ground-truth labels CSV.")
    parser.add_argument("--output", required=True, help="Path to write metrics JSON.")
    args = parser.parse_args(argv)

    metrics = evaluate_predictions(args.predictions, args.labels)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
