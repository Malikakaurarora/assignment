from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _ingest(sample_pdf_bytes: bytes) -> str:
    resp = client.post("/ingest", files={"file": ("sample.pdf", sample_pdf_bytes, "application/pdf")})
    assert resp.status_code == 200
    return resp.json()["doc_id"]


def test_answers_grounded_question_with_citation(sample_pdf_bytes: bytes) -> None:
    doc_id = _ingest(sample_pdf_bytes)
    resp = client.post("/answer", json={"doc_id": doc_id, "question": "What are the customer support hours?"})
    assert resp.status_code == 200

    body = resp.json()
    assert body["abstained"] is False
    assert body["citations"]
    assert body["citations"][0]["page"] == 1
    assert "9am" in body["answer"] or "6pm" in body["answer"]


def test_answers_question_grounded_on_second_page(sample_pdf_bytes: bytes) -> None:
    doc_id = _ingest(sample_pdf_bytes)
    resp = client.post("/answer", json={"doc_id": doc_id, "question": "What is the refund policy for medication?"})
    body = resp.json()

    assert body["abstained"] is False
    assert any(c["page"] == 2 for c in body["citations"])


def test_abstains_on_unanswerable_question(sample_pdf_bytes: bytes) -> None:
    doc_id = _ingest(sample_pdf_bytes)
    resp = client.post("/answer", json={"doc_id": doc_id, "question": "What is the capital of France?"})
    body = resp.json()

    assert body["abstained"] is True
    assert body["citations"] == []


def test_unknown_doc_id_returns_404() -> None:
    resp = client.post("/answer", json={"doc_id": "does-not-exist", "question": "anything?"})
    assert resp.status_code == 404
