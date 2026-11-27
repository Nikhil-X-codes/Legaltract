"""Phase 7 integration tests for FastAPI /health and /extract endpoints."""

from __future__ import annotations

import asyncio
import io
import json

import docx
import httpx

from agreement_extractor.api import create_app
from agreement_extractor.config import Settings
from agreement_extractor.llm import LLMProviderError, MockLLMProvider


def _make_docx_bytes(text: str) -> bytes:
    doc = docx.Document()
    doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_health_endpoint() -> None:
    app = create_app(
        settings=Settings(_env_file=None, max_upload_bytes=1024 * 1024),
        provider=MockLLMProvider([]),
    )

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            ui_resp = await client.get("/")
            assert ui_resp.status_code == 200
            assert "Agreement Metadata Extractor" in ui_resp.text

            resp = await client.get("/health")
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "ok"
            assert body["provider"] == "mock"
            assert body["max_upload_bytes"] == 1024 * 1024

    asyncio.run(_run())


def test_extract_endpoint_success_and_error_codes() -> None:
    valid_json = json.dumps(
        {
            "agreement_value": 10000,
            "agreement_start_date": "01.04.2010",
            "agreement_end_date": "30.03.2011",
            "renewal_notice_days": 90,
            "party_one": "P. JohnsonRavikumar",
            "party_two": "Saravanan BV",
        }
    )
    provider = MockLLMProvider([valid_json])
    app = create_app(
        settings=Settings(_env_file=None, max_upload_bytes=100_000),
        provider=provider,
    )
    docx_bytes = _make_docx_bytes("Monthly rent Rs. 10,000/- from 01.04.2010 to 30.03.2011.")

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1) Happy path DOCX upload
            ok_resp = await client.post(
                "/extract",
                files={
                    "file": (
                        "50070534-RENTAL-AGREEMENT.docx",
                        docx_bytes,
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    )
                },
            )
            assert ok_resp.status_code == 200
            data = ok_resp.json()
            assert data["document_id"] == "50070534-RENTAL-AGREEMENT"
            assert data["metadata"]["agreement_value"] == 10000
            assert data["evidence"]["status"] == "success"

            # 2) Unsupported media type -> 415
            resp_415 = await client.post(
                "/extract",
                files={"file": ("agreement.txt", b"hello", "text/plain")},
            )
            assert resp_415.status_code == 415

            # 3) Empty file -> 400
            resp_400 = await client.post(
                "/extract",
                files={"file": ("empty.docx", b"", "application/octet-stream")},
            )
            assert resp_400.status_code == 400

            # 4) Oversized file -> 413
            resp_413 = await client.post(
                "/extract",
                files={"file": ("oversized.docx", b"x" * 100_001, "application/octet-stream")},
            )
            assert resp_413.status_code == 413

            # 5) Corrupt DOCX -> 422
            resp_422 = await client.post(
                "/extract",
                files={"file": ("corrupt.docx", b"not-a-zip-archive", "application/octet-stream")},
            )
            assert resp_422.status_code == 422

    asyncio.run(_run())


def test_extract_endpoint_provider_unavailable_returns_503() -> None:
    app = create_app(
        settings=Settings(_env_file=None),
        provider=MockLLMProvider([LLMProviderError("Groq API down")]),
    )
    docx_bytes = _make_docx_bytes("Valid agreement text.")

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post(
                "/extract",
                files={"file": ("sample.docx", docx_bytes, "application/octet-stream")},
            )
            assert resp.status_code == 503
            assert "Groq API down" in resp.json()["detail"]

    asyncio.run(_run())
