"""Phase 2 tests for PNG and DOCX document readers, including synthetic and error cases."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import docx
import pytest
from PIL import Image, ImageDraw

from agreement_extractor.readers import (
    CorruptDocumentError,
    EmptyDocumentError,
    UnsupportedDocumentError,
    read_document,
    read_docx_bytes,
    read_png_bytes,
)

ASSIGNMENT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ASSIGNMENT_ROOT / "data" / "train"


def _make_synthetic_png_bytes(text_label: str = "SYNTHETIC") -> bytes:
    img = Image.new("RGB", (400, 120), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), text_label, fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_synthetic_docx_bytes(
    paragraphs: list[str] | None = None,
    table_rows: list[list[str]] | None = None,
    embedded_png: bytes | None = None,
) -> bytes:
    document = docx.Document()
    for para in paragraphs or []:
        document.add_paragraph(para)
    if table_rows:
        table = document.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, value in enumerate(row):
                table.cell(r_idx, c_idx).text = value
    if embedded_png is not None:
        document.add_picture(io.BytesIO(embedded_png))
    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()


def test_read_docx_preserves_paragraphs_and_tables_in_order() -> None:
    payload = _make_synthetic_docx_bytes(
        paragraphs=["RENTAL AGREEMENT", "Final clause."],
        table_rows=[["Monthly Rent", "5500"], ["Notice Days", "30"]],
    )
    # Build explicit order: paragraph -> table -> paragraph
    doc = docx.Document()
    doc.add_paragraph("First Paragraph")
    tbl = doc.add_table(rows=1, cols=2)
    tbl.cell(0, 0).text = "Party One"
    tbl.cell(0, 1).text = "Alice Smith"
    doc.add_paragraph("Second Paragraph")
    buf = io.BytesIO()
    doc.save(buf)

    result = read_docx_bytes(buf.getvalue(), "Sample-Agreement.pdf.docx")
    assert result.document_id == "Sample-Agreement"
    assert result.file_type == "docx"
    assert result.ocr_used is False
    first_idx = result.text.index("First Paragraph")
    tbl_idx = result.text.index("Party One | Alice Smith")
    second_idx = result.text.index("Second Paragraph")
    assert first_idx < tbl_idx < second_idx


def test_read_docx_image_only_falls_back_to_ocr() -> None:
    img_bytes = _make_synthetic_png_bytes("Agreement Value 7500")
    docx_bytes = _make_synthetic_docx_bytes(embedded_png=img_bytes)

    result = read_docx_bytes(
        docx_bytes,
        "Scanned-Doc.docx",
        ocr_fn=lambda _img: "Extracted from embedded scan",
    )
    assert result.ocr_used is True
    assert result.text == "Extracted from embedded scan"


def test_read_png_uses_ocr_callable_and_rejects_empty() -> None:
    png_bytes = _make_synthetic_png_bytes("Rent 4000")
    result = read_png_bytes(
        png_bytes,
        "24158401-Rental-Agreement.png",
        ocr_fn=lambda _img: "  Rent 4000  ",
    )
    assert result.document_id == "24158401-Rental-Agreement"
    assert result.file_type == "png"
    assert result.ocr_used is True
    assert result.text == "Rent 4000"

    with pytest.raises(EmptyDocumentError):
        read_png_bytes(png_bytes, "blank.png", ocr_fn=lambda _img: "   \n  ")


def test_readers_reject_invalid_corrupt_and_oversized_inputs(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedDocumentError):
        bad_ext = tmp_path / "notes.txt"
        bad_ext.write_text("hello", encoding="utf-8")
        read_document(bad_ext)

    with pytest.raises(CorruptDocumentError):
        read_png_bytes(b"not-a-png", "broken.png", ocr_fn=lambda _img: "x")

    with pytest.raises(CorruptDocumentError):
        read_docx_bytes(b"not-a-zip", "broken.docx")

    # Valid zip but missing word/document.xml
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("hello.txt", "world")
    with pytest.raises(CorruptDocumentError):
        read_docx_bytes(buf.getvalue(), "not-docx.docx")

    # Empty DOCX with no text and no images
    empty_docx = _make_synthetic_docx_bytes()
    with pytest.raises(EmptyDocumentError):
        read_docx_bytes(empty_docx, "empty.docx")

    # Oversized file check
    with pytest.raises(CorruptDocumentError):
        read_png_bytes(_make_synthetic_png_bytes(), "big.png", ocr_fn=lambda _img: "ok", max_bytes=10)


@pytest.mark.skipif(not TRAIN_DIR.exists(), reason="Local training dataset not present")
def test_read_all_training_docx_files_produce_nonempty_text() -> None:
    docx_files = sorted(p for p in TRAIN_DIR.iterdir() if p.suffix.lower() == ".docx")
    assert len(docx_files) == 7
    for path in docx_files:
        content = read_document(path)
        assert content.file_type == "docx"
        assert len(content.text.strip()) > 100


@pytest.mark.skipif(not TRAIN_DIR.exists(), reason="Local training dataset not present")
def test_read_all_training_png_files_produce_nonempty_text() -> None:
    png_files = sorted(p for p in TRAIN_DIR.iterdir() if p.suffix.lower() == ".png")
    assert len(png_files) == 3
    for path in png_files:
        content = read_document(path)
        assert content.file_type == "png"
        assert content.ocr_used is True
        assert len(content.text.strip()) > 100
