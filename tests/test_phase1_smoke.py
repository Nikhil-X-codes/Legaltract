"""Phase 1 smoke tests: environment, ID extraction, paths with spaces, and dataset inventory."""

from __future__ import annotations

from pathlib import Path

import pytest

from agreement_extractor.config import (
    REQUIRED_CSV_COLUMNS,
    Settings,
    extract_document_id,
    inventory_dataset,
    list_supported_documents,
)

ASSIGNMENT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ASSIGNMENT_ROOT / "data"


def test_extract_document_id_preserves_original_id_and_strips_full_suffix() -> None:
    assert (
        extract_document_id("156155545-Rental-Agreement-Kns-Home.pdf.docx")
        == "156155545-Rental-Agreement-Kns-Home"
    )
    assert extract_document_id("228094620-Rental-Agreement.pdf.docx") == "228094620-Rental-Agreement"
    assert extract_document_id("18325926-Rental-Agreement-1.docx") == "18325926-Rental-Agreement-1"
    assert extract_document_id("24158401-Rental-Agreement.png") == "24158401-Rental-Agreement"


def test_extract_document_id_handles_paths_with_spaces(tmp_path: Path) -> None:
    spaced_dir = tmp_path / "folder with spaces" / "sub dir"
    spaced_dir.mkdir(parents=True)
    doc = spaced_dir / "My Agreement v1.pdf.docx"
    doc.write_bytes(b"placeholder")

    docs = list_supported_documents(spaced_dir)
    assert docs == [doc]
    assert extract_document_id(docs[0]) == "My Agreement v1"


def test_extract_document_id_rejects_unsupported_extension() -> None:
    with pytest.raises(ValueError):
        extract_document_id("notes.txt")


def test_settings_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.extraction_provider == "groq"
    assert settings.groq_base_url == "https://api.groq.com/openai/v1"
    assert settings.groq_model == "llama-3.3-70b-versatile"
    assert settings.max_upload_bytes > 0
    assert list(REQUIRED_CSV_COLUMNS) == [
        "File Name",
        "Aggrement Value",
        "Aggrement Start Date",
        "Aggrement End Date",
        "Renewal Notice (Days)",
        "Party One",
        "Party Two",
    ]


@pytest.mark.skipif(not DATA_DIR.exists(), reason="Local dataset not present")
def test_dataset_inventory_matches_documented_anomalies() -> None:
    train_inv = inventory_dataset(DATA_DIR / "train", DATA_DIR / "train.csv")
    test_inv = inventory_dataset(DATA_DIR / "test", DATA_DIR / "test.csv")

    assert len(train_inv.files) == 10
    assert len(train_inv.csv_ids) == 10
    assert train_inv.files_without_labels == [
        "46239065-Standard-Rental-Agreement-Rental-With-Performance-Fee"
    ]
    assert train_inv.labels_without_files == ["24158401-Rental-Agreement"]
    assert len(train_inv.matched_ids) == 9
    assert train_inv.duplicate_file_ids == []
    assert train_inv.duplicate_csv_ids == []
    assert train_inv.unsupported_files == []

    assert len(test_inv.files) == 4
    assert len(test_inv.csv_ids) == 4
    assert test_inv.files_without_labels == []
    assert test_inv.labels_without_files == []
    assert set(train_inv.csv_ids) & set(test_inv.csv_ids) == {"24158401-Rental-Agreement"}
