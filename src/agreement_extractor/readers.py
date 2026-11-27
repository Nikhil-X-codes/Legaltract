"""Document ingestion readers for PNG scans (OCR) and DOCX agreements."""

from __future__ import annotations

import io
import os
import shutil
import zipfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable, Literal
from xml.etree import ElementTree as ET

import docx
from docx.document import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from PIL import Image, ImageOps, UnidentifiedImageError
import pytesseract
from pytesseract import TesseractError, TesseractNotFoundError

from agreement_extractor.config import Settings, extract_document_id

DEFAULT_MAX_FILE_BYTES = 20 * 1024 * 1024
SUPPORTED_IMAGE_MEDIA_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
COMMON_TESSERACT_PATHS = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    r"C:\Users\NIKHIL_007\AppData\Local\Programs\Tesseract-OCR\tesseract.exe",
)


class DocumentReadError(Exception):
    """Base exception for document ingestion failures."""


class UnsupportedDocumentError(DocumentReadError):
    """Raised when file extension or content type is unsupported."""


class EmptyDocumentError(DocumentReadError):
    """Raised when no readable text can be extracted from a document."""


class CorruptDocumentError(DocumentReadError):
    """Raised when a document file is unreadable, truncated, or malformed."""


class OcrUnavailableError(DocumentReadError):
    """Raised when OCR is required but Tesseract is unavailable."""


@dataclass(frozen=True)
class DocumentContent:
    """Extracted plain-text representation of an agreement document."""

    document_id: str
    filename: str
    file_type: Literal["png", "docx"]
    text: str
    ocr_used: bool = False
    warnings: list[str] = field(default_factory=list)


OcrCallable = Callable[[Image.Image], str]


def resolve_tesseract_cmd(configured_cmd: str | None = None) -> str | None:
    """Locate the Tesseract binary from config, PATH, or standard Windows install paths."""
    if configured_cmd:
        if Path(configured_cmd).is_file() or shutil.which(configured_cmd):
            return configured_cmd
        return None
    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd and (Path(env_cmd).is_file() or shutil.which(env_cmd)):
        return env_cmd
    which_cmd = shutil.which("tesseract")
    if which_cmd:
        return which_cmd
    for candidate in COMMON_TESSERACT_PATHS:
        if Path(candidate).is_file():
            return candidate
    return None


def _preprocess_image_for_ocr(image: Image.Image) -> Image.Image:
    """Apply orientation correction and conservative grayscale/contrast preprocessing."""
    oriented = ImageOps.exif_transpose(image)
    gray = oriented.convert("L")
    return ImageOps.autocontrast(gray, cutoff=1)


def _apply_osd_orientation_if_available(
    image: Image.Image, tesseract_cmd: str | None, warnings: list[str]
) -> Image.Image:
    """Rotate image when Tesseract OSD confidently detects 90/180/270-degree rotation."""
    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    try:
        osd = pytesseract.image_to_osd(image, output_type=pytesseract.Output.DICT)
        rotate = int(osd.get("rotate", 0) or 0)
        if rotate in (90, 180, 270):
            # PIL rotate is counter-clockwise; OSD 'rotate' is clockwise degrees needed.
            return image.rotate(-rotate, expand=True)
    except (TesseractError, TesseractNotFoundError, ValueError, KeyError, TypeError) as exc:
        warnings.append(f"OSD orientation check skipped: {exc}")
    return image


@lru_cache(maxsize=1)
def _get_rapidocr_engine():
    """Lazily initialize and cache a single RapidOCR ONNX runtime instance."""
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def _default_rapidocr_ocr(image: Image.Image) -> str:
    """Run local ONNX RapidOCR as an open-source zero-UAC fallback when Tesseract is absent."""
    try:
        import numpy as np
        engine = _get_rapidocr_engine()
    except ImportError as exc:
        raise OcrUnavailableError(
            "Neither Tesseract OCR nor rapidocr-onnxruntime is available."
        ) from exc

    prepared = _preprocess_image_for_ocr(image).convert("RGB")
    result, _ = engine(np.array(prepared))
    if not result:
        return ""

    # Group OCR spans into visual lines using vertical midpoint tolerance so layout is preserved.
    items: list[tuple[float, float, float, str]] = []
    for entry in result:
        box, text, _score = entry
        ys = [pt[1] for pt in box]
        xs = [pt[0] for pt in box]
        y_mid = (min(ys) + max(ys)) / 2.0
        height = max(1.0, max(ys) - min(ys))
        items.append((y_mid, min(xs), height, str(text).strip()))

    items.sort(key=lambda item: (item[0], item[1]))
    lines: list[list[tuple[float, float, float, str]]] = []
    for item in items:
        if not item[3]:
            continue
        if not lines:
            lines.append([item])
            continue
        prev_y = sum(x[0] for x in lines[-1]) / len(lines[-1])
        prev_h = sum(x[2] for x in lines[-1]) / len(lines[-1])
        if abs(item[0] - prev_y) <= max(10.0, 0.6 * prev_h):
            lines[-1].append(item)
        else:
            lines.append([item])

    formatted_lines = [
        " ".join(tok[3] for tok in sorted(line, key=lambda x: x[1]))
        for line in lines
    ]
    return "\n".join(formatted_lines)


def _default_tesseract_ocr(
    image: Image.Image, settings: Settings | None = None, warnings: list[str] | None = None
) -> str:
    """Run Tesseract OCR (primary) or RapidOCR fallback on a preprocessed PIL image."""
    resolved_settings = settings or Settings(_env_file=None)
    warn_list = warnings if warnings is not None else []
    engine_pref = resolved_settings.ocr_fallback_engine

    if engine_pref == "rapidocr":
        return _default_rapidocr_ocr(image)

    cmd = resolve_tesseract_cmd(resolved_settings.tesseract_cmd)
    if cmd is None:
        if engine_pref == "auto":
            warn_list.append(
                "Tesseract binary not found; used rapidocr-onnxruntime fallback."
            )
            return _default_rapidocr_ocr(image)
        raise OcrUnavailableError(
            "Tesseract OCR executable not found. Install Tesseract OCR or set TESSERACT_CMD."
        )
    pytesseract.pytesseract.tesseract_cmd = cmd
    prepared = _preprocess_image_for_ocr(image)
    prepared = _apply_osd_orientation_if_available(prepared, cmd, warn_list)
    try:
        text = pytesseract.image_to_string(prepared, config="--psm 6")
        if not text.strip():
            text = pytesseract.image_to_string(prepared)
        return text
    except TesseractNotFoundError as exc:
        if engine_pref == "auto":
            warn_list.append(
                f"Tesseract execution failed ({exc}); used rapidocr-onnxruntime fallback."
            )
            return _default_rapidocr_ocr(image)
        raise OcrUnavailableError(
            "Tesseract OCR executable could not be executed."
        ) from exc
    except TesseractError as exc:
        raise CorruptDocumentError(f"Tesseract OCR failed: {exc}") from exc


def _validate_path_and_size(path: Path, max_bytes: int) -> None:
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Document file not found: {path}")
    size = path.stat().st_size
    if size == 0:
        raise CorruptDocumentError(f"Document file is empty (0 bytes): {path.name}")
    if size > max_bytes:
        raise CorruptDocumentError(
            f"Document file exceeds maximum size ({size} > {max_bytes} bytes): {path.name}"
        )


def _detect_file_type(filename: str) -> Literal["png", "docx"]:
    lower = filename.lower()
    if lower.endswith(".png"):
        return "png"
    if lower.endswith(".pdf.docx") or lower.endswith(".docx"):
        return "docx"
    raise UnsupportedDocumentError(
        f"Unsupported document format for '{filename}'. Only .png and .docx are supported."
    )


def read_png_bytes(
    data: bytes,
    filename: str,
    *,
    settings: Settings | None = None,
    ocr_fn: OcrCallable | None = None,
    max_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> DocumentContent:
    """Read and OCR a PNG image from raw bytes."""
    if not data:
        raise CorruptDocumentError(f"PNG file is empty (0 bytes): {filename}")
    if len(data) > max_bytes:
        raise CorruptDocumentError(f"PNG file exceeds maximum allowed size: {filename}")

    warnings: list[str] = []
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            if img.format and img.format.upper() != "PNG":
                raise UnsupportedDocumentError(
                    f"Expected PNG image content for '{filename}', got {img.format}."
                )
            prepared = _preprocess_image_for_ocr(img)
            if ocr_fn is not None:
                text = ocr_fn(prepared)
            else:
                text = _default_tesseract_ocr(img, settings=settings, warnings=warnings)
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise CorruptDocumentError(f"Invalid or corrupt PNG image '{filename}': {exc}") from exc

    cleaned = text.strip()
    if not cleaned:
        raise EmptyDocumentError(f"OCR extracted no readable text from PNG '{filename}'.")

    return DocumentContent(
        document_id=extract_document_id(filename),
        filename=filename,
        file_type="png",
        text=cleaned,
        ocr_used=True,
        warnings=warnings,
    )


def _iter_block_items(document: DocxDocument):
    """Yield Paragraph and Table objects in exact document body order."""
    body = document.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, document)
        elif isinstance(child, CT_Tbl):
            yield Table(child, document)


def _format_table(table: Table) -> str:
    """Format a DOCX table while deduplicating horizontally/vertically merged cell refs."""
    row_lines: list[str] = []
    for row in table.rows:
        seen_tcs: set[int] = set()
        cells_text: list[str] = []
        for cell in row.cells:
            tc_id = id(cell._tc)
            if tc_id in seen_tcs:
                continue
            seen_tcs.add(tc_id)
            cell_value = " ".join(
                part.strip() for part in cell.text.splitlines() if part.strip()
            )
            cells_text.append(cell_value)
        if any(cells_text):
            row_lines.append(" | ".join(cells_text))
    return "\n".join(row_lines)


def _extract_docx_embedded_images_text(
    data: bytes,
    *,
    settings: Settings | None = None,
    ocr_fn: OcrCallable | None = None,
    warnings: list[str],
) -> tuple[str, bool]:
    """Run OCR over embedded media images inside a DOCX zip archive."""
    chunks: list[str] = []
    ocr_used = False
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        media_names = sorted(
            name
            for name in archive.namelist()
            if name.startswith("word/media/")
            and name.lower().endswith(SUPPORTED_IMAGE_MEDIA_SUFFIXES)
        )
        for media_name in media_names:
            raw_img = archive.read(media_name)
            try:
                with Image.open(io.BytesIO(raw_img)) as img:
                    img.load()
                    if ocr_fn is not None:
                        ocr_text = ocr_fn(_preprocess_image_for_ocr(img))
                    else:
                        ocr_text = _default_tesseract_ocr(
                            img, settings=settings, warnings=warnings
                        )
                    ocr_used = True
                    if ocr_text.strip():
                        chunks.append(ocr_text.strip())
            except OcrUnavailableError:
                raise
            except (UnidentifiedImageError, OSError, CorruptDocumentError) as exc:
                warnings.append(f"Skipped unreadable embedded image '{media_name}': {exc}")
    return "\n\n".join(chunks), ocr_used


def read_docx_bytes(
    data: bytes,
    filename: str,
    *,
    settings: Settings | None = None,
    ocr_fn: OcrCallable | None = None,
    max_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> DocumentContent:
    """Read paragraphs and tables in order from a DOCX file, with OCR fallback for image-only DOCX."""
    if not data:
        raise CorruptDocumentError(f"DOCX file is empty (0 bytes): {filename}")
    if len(data) > max_bytes:
        raise CorruptDocumentError(f"DOCX file exceeds maximum allowed size: {filename}")

    warnings: list[str] = []
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if "word/document.xml" not in archive.namelist():
                raise CorruptDocumentError(
                    f"File '{filename}' is not a valid DOCX archive (missing word/document.xml)."
                )
        document = docx.Document(io.BytesIO(data))
    except (zipfile.BadZipFile, ET.ParseError, KeyError, ValueError, OSError) as exc:
        raise CorruptDocumentError(f"Invalid or corrupt DOCX file '{filename}': {exc}") from exc

    blocks: list[str] = []
    for item in _iter_block_items(document):
        if isinstance(item, Paragraph):
            para_text = item.text.strip()
            if para_text:
                blocks.append(para_text)
        elif isinstance(item, Table):
            table_text = _format_table(item)
            if table_text:
                blocks.append(table_text)

    combined_text = "\n".join(blocks).strip()
    ocr_used = False

    if not combined_text:
        embedded_text, ocr_used = _extract_docx_embedded_images_text(
            data, settings=settings, ocr_fn=ocr_fn, warnings=warnings
        )
        combined_text = embedded_text.strip()
    elif len(combined_text) < 200:
        # Hybrid fallback: if document body has minimal text alongside embedded scans, append OCR text.
        try:
            embedded_text, used = _extract_docx_embedded_images_text(
                data, settings=settings, ocr_fn=ocr_fn, warnings=warnings
            )
            if used and embedded_text.strip():
                combined_text = f"{combined_text}\n\n{embedded_text.strip()}".strip()
                ocr_used = True
        except OcrUnavailableError as exc:
            warnings.append(str(exc))

    if not combined_text:
        raise EmptyDocumentError(
            f"DOCX file '{filename}' contains no extractable text or readable embedded images."
        )

    return DocumentContent(
        document_id=extract_document_id(filename),
        filename=filename,
        file_type="docx",
        text=combined_text,
        ocr_used=ocr_used,
        warnings=warnings,
    )


def read_document_bytes(
    data: bytes,
    filename: str,
    *,
    settings: Settings | None = None,
    ocr_fn: OcrCallable | None = None,
    max_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> DocumentContent:
    """Read either a PNG or DOCX document from raw bytes based on its filename extension."""
    file_type = _detect_file_type(filename)
    if file_type == "png":
        return read_png_bytes(
            data, filename, settings=settings, ocr_fn=ocr_fn, max_bytes=max_bytes
        )
    return read_docx_bytes(
        data, filename, settings=settings, ocr_fn=ocr_fn, max_bytes=max_bytes
    )


def read_document(
    path: str | Path,
    *,
    settings: Settings | None = None,
    ocr_fn: OcrCallable | None = None,
    max_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> DocumentContent:
    """Read a PNG or DOCX agreement file from disk."""
    doc_path = Path(path)
    _detect_file_type(doc_path.name)
    _validate_path_and_size(doc_path, max_bytes=max_bytes)
    data = doc_path.read_bytes()
    return read_document_bytes(
        data, doc_path.name, settings=settings, ocr_fn=ocr_fn, max_bytes=max_bytes
    )
