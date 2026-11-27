"""Pydantic schemas and CSV serialization helpers for extracted agreement metadata."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agreement_extractor.config import REQUIRED_CSV_COLUMNS


class AgreementMetadata(BaseModel):
    """Six nullable semantic metadata fields extracted from a rental agreement."""

    model_config = ConfigDict(extra="ignore")

    agreement_value: float | int | None = Field(
        default=None,
        description="Numeric monthly/recurring rental value without currency symbols.",
    )
    agreement_start_date: str | None = Field(
        default=None,
        description="Agreement start/effective date in DD.MM.YYYY format.",
    )
    agreement_end_date: str | None = Field(
        default=None,
        description="Agreement end/expiration date in DD.MM.YYYY format.",
    )
    renewal_notice_days: int | None = Field(
        default=None,
        description="Renewal or termination notice period in days as an integer.",
    )
    party_one: str | None = Field(
        default=None,
        description="First contracting party (owner/landlord/lessor), including multiple names.",
    )
    party_two: str | None = Field(
        default=None,
        description="Second contracting party (tenant/lessee/resident), including multiple names.",
    )

    @field_validator("agreement_value", mode="before")
    @classmethod
    def _coerce_agreement_value(cls, value: object) -> float | int | None:
        if value is None or value == "":
            return None
        if isinstance(value, bool):
            raise ValueError("agreement_value cannot be a boolean")
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            return int(value) if value.is_integer() else value
        if isinstance(value, str):
            cleaned = value.strip().replace(",", "")
            if not cleaned:
                return None
            num = float(cleaned)
            return int(num) if num.is_integer() else num
        raise ValueError(f"Invalid agreement_value: {value!r}")

    @field_validator("renewal_notice_days", mode="before")
    @classmethod
    def _coerce_renewal_notice_days(cls, value: object) -> int | None:
        if value is None or value == "":
            return None
        if isinstance(value, bool):
            raise ValueError("renewal_notice_days cannot be a boolean")
        if isinstance(value, int):
            return value
        if isinstance(value, float):
            if not value.is_integer():
                raise ValueError(f"renewal_notice_days must be an integer, got {value}")
            return int(value)
        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned:
                return None
            num = float(cleaned)
            if not num.is_integer():
                raise ValueError(f"renewal_notice_days must be an integer, got {value!r}")
            return int(num)
        raise ValueError(f"Invalid renewal_notice_days: {value!r}")

    @field_validator(
        "agreement_start_date",
        "agreement_end_date",
        "party_one",
        "party_two",
        mode="before",
    )
    @classmethod
    def _coerce_optional_str(cls, value: object) -> str | None:
        if value is None:
            return None
        text = str(value)
        if not text.strip():
            return None
        return text

    def to_csv_row(self, document_id: str) -> dict[str, str]:
        """Serialize metadata into the exact required submission CSV columns."""
        if self.agreement_value is None:
            value_str = ""
        elif isinstance(self.agreement_value, float) and self.agreement_value.is_integer():
            value_str = str(int(self.agreement_value))
        else:
            value_str = str(self.agreement_value)

        notice_str = (
            "" if self.renewal_notice_days is None else str(self.renewal_notice_days)
        )

        row = {
            "File Name": document_id,
            "Aggrement Value": value_str,
            "Aggrement Start Date": self.agreement_start_date or "",
            "Aggrement End Date": self.agreement_end_date or "",
            "Renewal Notice (Days)": notice_str,
            "Party One": self.party_one or "",
            "Party Two": self.party_two or "",
        }
        return {col: row[col] for col in REQUIRED_CSV_COLUMNS}


def check_calendar_date_flag(field_name: str, date_str: str | None) -> str | None:
    """Return a diagnostic flag if a non-empty date string is not a valid DD.MM.YYYY calendar date."""
    if not date_str:
        return None
    candidate = date_str.strip()
    try:
        datetime.strptime(candidate, "%d.%m.%Y")
        return None
    except ValueError:
        return f"{field_name} '{date_str}' is not a valid DD.MM.YYYY calendar date (preserved raw)."


class ExtractionEvidence(BaseModel):
    """Execution status and diagnostic metadata separated from submission fields."""

    status: Literal["success", "failed"]
    provider: str
    model: str | None = None
    attempts: int = 1
    ocr_used: bool = False
    flags: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class ExtractionResult(BaseModel):
    """Complete extraction response pairing six metadata fields with status/diagnostics."""

    document_id: str
    filename: str
    metadata: AgreementMetadata = Field(default_factory=AgreementMetadata)
    evidence: ExtractionEvidence
