"""Configuration settings and dataset inventory helpers for agreement_extractor."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REQUIRED_CSV_COLUMNS: tuple[str, ...] = (
    "File Name",
    "Aggrement Value",
    "Aggrement Start Date",
    "Aggrement End Date",
    "Renewal Notice (Days)",
    "Party One",
    "Party Two",
)

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".pdf.docx", ".docx", ".png")

TEST_OVERLAPPING_ID = "24158401-Rental-Agreement"
DUPLICATE_DEV_GROUP_IDS: tuple[str, ...] = (
    "6683127-House-Rental-Contract-GERALDINE-GALINATO-v2-Page-1",
    "6683129-House-Rental-Contract-Geraldine-Galinato-v2",
)


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    extraction_provider: Literal["groq", "mock"] = "groq"
    groq_api_key: str | None = None
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_model: str = "llama-3.3-70b-versatile"
    groq_timeout_seconds: float = Field(default=60.0, gt=0)

    tesseract_cmd: str | None = None
    ocr_fallback_engine: Literal["auto", "tesseract", "rapidocr", "none"] = "auto"

    max_upload_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)


def get_settings() -> Settings:
    """Return an instantiated Settings object."""
    return Settings()


def extract_document_id(path_or_name: str | Path) -> str:
    """Return the document ID by stripping the complete .pdf.docx, .docx, or .png suffix."""
    name = Path(path_or_name).name
    lower_name = name.lower()
    for suffix in SUPPORTED_EXTENSIONS:
        if lower_name.endswith(suffix):
            return name[: len(name) - len(suffix)]
    raise ValueError(f"Unsupported file extension for document '{name}'")


def is_supported_document(path: Path) -> bool:
    """Return True if path is a file with a supported agreement extension."""
    if not path.is_file():
        return False
    lower_name = path.name.lower()
    return any(lower_name.endswith(suffix) for suffix in SUPPORTED_EXTENSIONS)


def list_supported_documents(directory: str | Path) -> list[Path]:
    """Return deterministically sorted supported documents inside a directory."""
    root = Path(directory)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Document directory not found: {root}")
    docs = [p for p in root.iterdir() if is_supported_document(p)]
    return sorted(docs, key=lambda p: (extract_document_id(p), p.name))


@dataclass(frozen=True)
class DatasetInventory:
    """Inventory summary comparing document files in a folder against a CSV label file."""

    files: list[str]
    file_ids: list[str]
    csv_ids: list[str]
    matched_ids: list[str]
    files_without_labels: list[str]
    labels_without_files: list[str]
    duplicate_file_ids: list[str]
    duplicate_csv_ids: list[str]
    unsupported_files: list[str]


def _find_duplicates(items: list[str]) -> list[str]:
    seen: set[str] = set()
    dups: list[str] = []
    for item in items:
        if item in seen and item not in dups:
            dups.append(item)
        seen.add(item)
    return dups


def inventory_dataset(docs_dir: str | Path, csv_path: str | Path) -> DatasetInventory:
    """Inspect a document folder and its label CSV, reporting matches, gaps, and duplicates."""
    docs_root = Path(docs_dir)
    csv_file = Path(csv_path)

    all_entries = sorted(p for p in docs_root.iterdir() if p.is_file())
    supported_files: list[Path] = []
    unsupported_files: list[str] = []
    for entry in all_entries:
        if is_supported_document(entry):
            supported_files.append(entry)
        else:
            unsupported_files.append(entry.name)

    file_ids = [extract_document_id(p) for p in supported_files]

    with csv_file.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or list(reader.fieldnames) != list(REQUIRED_CSV_COLUMNS):
            raise ValueError(
                f"Unexpected CSV columns in {csv_file}: {reader.fieldnames} != {list(REQUIRED_CSV_COLUMNS)}"
            )
        csv_ids = [row["File Name"] for row in reader]

    file_id_set = set(file_ids)
    csv_id_set = set(csv_ids)

    return DatasetInventory(
        files=[p.name for p in supported_files],
        file_ids=file_ids,
        csv_ids=csv_ids,
        matched_ids=sorted(file_id_set & csv_id_set),
        files_without_labels=sorted(file_id_set - csv_id_set),
        labels_without_files=sorted(csv_id_set - file_id_set),
        duplicate_file_ids=_find_duplicates(file_ids),
        duplicate_csv_ids=_find_duplicates(csv_ids),
        unsupported_files=unsupported_files,
    )
