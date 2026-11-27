"""Semantic metadata extraction orchestration with schema validation and bounded retry."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from agreement_extractor.config import Settings
from agreement_extractor.llm import LLMProvider, LLMProviderError, build_provider
from agreement_extractor.prompts import (
    DEFAULT_FEW_SHOT_EXAMPLES,
    FewShotExample,
    PromptStyle,
    build_extraction_messages,
    build_repair_prompt,
)
from agreement_extractor.readers import (
    DocumentContent,
    DocumentReadError,
    read_document,
    read_document_bytes,
)
from agreement_extractor.schemas import (
    AgreementMetadata,
    ExtractionEvidence,
    ExtractionResult,
    check_calendar_date_flag,
)


def _strip_markdown_fences(raw_text: str) -> str:
    """Remove optional surrounding markdown code fences without extracting fields via regex."""
    stripped = raw_text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return stripped


def _parse_metadata_json(raw_output: str) -> AgreementMetadata:
    cleaned = _strip_markdown_fences(raw_output)
    payload = json.loads(cleaned)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object, got {type(payload).__name__}")
    return AgreementMetadata.model_validate(payload)


def extract_metadata_from_content(
    content: DocumentContent,
    provider: LLMProvider,
    *,
    prompt_style: PromptStyle = "few_shot",
    few_shot_examples: tuple[FewShotExample, ...] = DEFAULT_FEW_SHOT_EXAMPLES,
) -> ExtractionResult:
    """Extract six structured metadata fields from already-ingested document text."""
    schema = AgreementMetadata.model_json_schema()
    system_prompt, user_prompt = build_extraction_messages(
        content.text,
        prompt_style=prompt_style,
        few_shot_examples=few_shot_examples,
    )

    warnings = list(content.warnings)
    attempts = 0
    last_raw = ""
    last_error = ""

    for attempt in (1, 2):
        attempts = attempt
        prompt_for_turn = (
            user_prompt
            if attempt == 1
            else build_repair_prompt(content.text, last_raw, last_error)
        )
        try:
            raw_output = provider.generate_json(system_prompt, prompt_for_turn, schema)
        except LLMProviderError as exc:
            return ExtractionResult(
                document_id=content.document_id,
                filename=content.filename,
                metadata=AgreementMetadata(),
                evidence=ExtractionEvidence(
                    status="failed",
                    provider=provider.provider_name,
                    model=provider.model_name,
                    attempts=attempts,
                    ocr_used=content.ocr_used,
                    warnings=warnings,
                    error=str(exc),
                ),
            )

        last_raw = raw_output
        try:
            metadata = _parse_metadata_json(raw_output)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_error = str(exc)
            continue

        flags: list[str] = []
        for field_name, value in (
            ("agreement_start_date", metadata.agreement_start_date),
            ("agreement_end_date", metadata.agreement_end_date),
        ):
            flag = check_calendar_date_flag(field_name, value)
            if flag:
                flags.append(flag)

        return ExtractionResult(
            document_id=content.document_id,
            filename=content.filename,
            metadata=metadata,
            evidence=ExtractionEvidence(
                status="success",
                provider=provider.provider_name,
                model=provider.model_name,
                attempts=attempts,
                ocr_used=content.ocr_used,
                flags=flags,
                warnings=warnings,
            ),
        )

    return ExtractionResult(
        document_id=content.document_id,
        filename=content.filename,
        metadata=AgreementMetadata(),
        evidence=ExtractionEvidence(
            status="failed",
            provider=provider.provider_name,
            model=provider.model_name,
            attempts=attempts,
            ocr_used=content.ocr_used,
            warnings=warnings,
            error=f"Malformed model output after {attempts} attempts: {last_error}",
        ),
    )


def extract_from_file(
    path: str | Path,
    *,
    settings: Settings | None = None,
    provider: LLMProvider | None = None,
    prompt_style: PromptStyle = "few_shot",
    few_shot_examples: tuple[FewShotExample, ...] = DEFAULT_FEW_SHOT_EXAMPLES,
) -> ExtractionResult:
    """Ingest a PNG or DOCX file and extract metadata without exposing any ground-truth labels."""
    cfg = settings or Settings()
    active_provider = provider or build_provider(cfg)
    doc_path = Path(path)
    try:
        content = read_document(doc_path, settings=cfg)
    except (DocumentReadError, FileNotFoundError) as exc:
        from agreement_extractor.config import extract_document_id

        try:
            doc_id = extract_document_id(doc_path)
        except ValueError:
            doc_id = doc_path.stem
        return ExtractionResult(
            document_id=doc_id,
            filename=doc_path.name,
            metadata=AgreementMetadata(),
            evidence=ExtractionEvidence(
                status="failed",
                provider=active_provider.provider_name,
                model=active_provider.model_name,
                attempts=0,
                error=str(exc),
            ),
        )

    return extract_metadata_from_content(
        content,
        active_provider,
        prompt_style=prompt_style,
        few_shot_examples=few_shot_examples,
    )


def extract_from_bytes(
    data: bytes,
    filename: str,
    *,
    settings: Settings | None = None,
    provider: LLMProvider | None = None,
    prompt_style: PromptStyle = "few_shot",
) -> ExtractionResult:
    """Ingest raw PNG/DOCX bytes (e.g., from API upload) and extract metadata."""
    cfg = settings or Settings()
    active_provider = provider or build_provider(cfg)
    content = read_document_bytes(
        data, filename, settings=cfg, max_bytes=cfg.max_upload_bytes
    )
    return extract_metadata_from_content(
        content,
        active_provider,
        prompt_style=prompt_style,
    )
