"""Synthetic tests for Phase 6 official per-field recall evaluation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from agreement_extractor.config import REQUIRED_CSV_COLUMNS, TEST_OVERLAPPING_ID
from agreement_extractor.evaluate import EvaluationError, evaluate_predictions, main


def _write_csv(path: Path, rows: list[list[str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(REQUIRED_CSV_COLUMNS)
        writer.writerows(rows)


def test_evaluate_100_percent_75_percent_and_0_percent(tmp_path: Path) -> None:
    labels_csv = tmp_path / "labels.csv"
    preds_100 = tmp_path / "preds_100.csv"
    preds_75 = tmp_path / "preds_75.csv"
    preds_0 = tmp_path / "preds_0.csv"

    label_rows = [
        ["doc-1", "1000", "01.01.2020", "31.12.2020", "30", "Alice", "Bob"],
        ["doc-2", "2000", "01.02.2020", "31.01.2021", "60", "Carol", "Dave"],
        ["doc-3", "3000", "01.03.2020", "28.02.2021", "90", "Eve", "Frank"],
        [TEST_OVERLAPPING_ID, "4000", "01.04.2020", "31.03.2021", "60", "Grace", "Heidi"],
    ]
    _write_csv(labels_csv, label_rows)
    _write_csv(preds_100, label_rows)
    _write_csv(
        preds_75,
        [
            label_rows[0],
            label_rows[1],
            label_rows[2],
            [TEST_OVERLAPPING_ID, "9999", "01.04.2020", "31.03.2021", "60", "Grace", "Heidi"],
        ],
    )
    _write_csv(
        preds_0,
        [
            ["doc-1", "", "", "", "", "", ""],
            ["doc-2", "", "", "", "", "", ""],
            ["doc-3", "", "", "", "", "", ""],
            [TEST_OVERLAPPING_ID, "", "", "", "", "", ""],
        ],
    )

    m100 = evaluate_predictions(preds_100, labels_csv)
    assert m100["official_exact_match"]["micro_recall"] == 1.0
    assert m100["secondary_held_out_excluding_overlap"]["total_documents"] == 3

    m75 = evaluate_predictions(preds_75, labels_csv)
    assert m75["official_exact_match"]["per_field"]["Aggrement Value"]["recall"] == 0.75
    assert m75["official_exact_match"]["per_field"]["Aggrement Value"]["recall_pct"] == 75.0
    assert m75["official_exact_match"]["per_field"]["Party One"]["recall"] == 1.0
    assert (
        m75["secondary_held_out_excluding_overlap"]["per_field"]["Aggrement Value"]["recall"] == 1.0
    )

    m0 = evaluate_predictions(preds_0, labels_csv)
    assert m0["official_exact_match"]["micro_recall"] == 0.0


def test_evaluate_whitespace_strictness_missing_predictions_and_nulls(tmp_path: Path) -> None:
    labels_csv = tmp_path / "labels.csv"
    preds_csv = tmp_path / "preds.csv"

    _write_csv(
        labels_csv,
        [
            ["doc-1", "5000", "01.04.2010 ", "30.03.2011", "", " P. A", "B "],
            ["doc-2", "6000", "01.05.2010", "30.04.2011", "30", "C", "D"],
        ],
    )
    # doc-1 has trimmed whitespace (must fail primary exact match, pass diagnostic normalized)
    # doc-2 is completely missing from predictions (counts as mismatch for all fields)
    _write_csv(
        preds_csv,
        [
            ["doc-1", "5000", "01.04.2010", "30.03.2011", "", "P. A", "B"],
        ],
    )

    metrics = evaluate_predictions(preds_csv, labels_csv)
    assert metrics["missing_prediction_ids"] == ["doc-2"]
    assert metrics["official_exact_match"]["per_field"]["Aggrement Value"]["recall"] == 0.5
    assert metrics["official_exact_match"]["per_field"]["Aggrement Start Date"]["recall"] == 0.0
    assert metrics["official_exact_match"]["per_field"]["Party One"]["recall"] == 0.0
    assert metrics["official_exact_match"]["per_field"]["Renewal Notice (Days)"]["recall"] == 0.5
    assert metrics["diagnostic_trimmed_normalized"]["per_field"]["Aggrement Start Date"]["recall"] == 0.5
    assert metrics["diagnostic_trimmed_normalized"]["per_field"]["Party One"]["recall"] == 0.5


def test_evaluate_rejects_duplicate_and_extra_ids_and_writes_json_cli(tmp_path: Path) -> None:
    labels_csv = tmp_path / "labels.csv"
    dup_preds = tmp_path / "dup.csv"
    extra_preds = tmp_path / "extra.csv"
    good_preds = tmp_path / "good.csv"
    out_json = tmp_path / "metrics.json"

    _write_csv(labels_csv, [["doc-1", "1000", "01.01.2020", "31.12.2020", "30", "A", "B"]])
    _write_csv(
        dup_preds,
        [
            ["doc-1", "1000", "01.01.2020", "31.12.2020", "30", "A", "B"],
            ["doc-1", "1000", "01.01.2020", "31.12.2020", "30", "A", "B"],
        ],
    )
    _write_csv(
        extra_preds,
        [
            ["doc-1", "1000", "01.01.2020", "31.12.2020", "30", "A", "B"],
            ["doc-extra", "1000", "01.01.2020", "31.12.2020", "30", "A", "B"],
        ],
    )
    _write_csv(good_preds, [["doc-1", "1000", "01.01.2020", "31.12.2020", "30", "A", "B"]])

    with pytest.raises(EvaluationError):
        evaluate_predictions(dup_preds, labels_csv)
    with pytest.raises(EvaluationError):
        evaluate_predictions(extra_preds, labels_csv)

    exit_code = main(["--predictions", str(good_preds), "--labels", str(labels_csv), "--output", str(out_json)])
    assert exit_code == 0
    written = json.loads(out_json.read_text(encoding="utf-8"))
    assert written["official_exact_match"]["micro_recall"] == 1.0
