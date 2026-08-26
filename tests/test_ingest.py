from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_ingest_returns_doc_handle(sample_pdf_bytes: bytes) -> None:
    resp = client.post("/ingest", files={"file": ("sample.pdf", sample_pdf_bytes, "application/pdf")})
    assert resp.status_code == 200

    body = resp.json()
    assert body["pages"] == 2
    assert body["chunks"] >= 2
    assert body["doc_id"]


def test_ingest_rejects_non_pdf() -> None:
    resp = client.post("/ingest", files={"file": ("notes.txt", b"hello world", "text/plain")})
    assert resp.status_code == 400


def test_ingest_rejects_empty_file() -> None:
    resp = client.post("/ingest", files={"file": ("empty.pdf", b"", "application/pdf")})
    assert resp.status_code == 400
