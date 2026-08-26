# OneRx PDF QA Service

Real-time PDF ingestion → vector store → grounded, cited answers. Built with FastAPI.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

pip install -r requirements.txt
```

Requires Python 3.11+.

> `sentence-transformers` (used for embeddings) pulls in `torch`, which is a large
> download. If you'd rather skip it, remove that line from `requirements.txt` before
> installing — the service automatically falls back to a lightweight, fully offline
> hashing embedder (see [DESIGN.md](DESIGN.md)). Either way it runs with no API key.

## Run

```bash
uvicorn app.main:app --reload
```

The API is now at `http://127.0.0.1:8000` (docs at `/docs`).

## Use it

**1. Ingest a PDF**

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -F "file=@/path/to/document.pdf"
```

```json
{ "doc_id": "a1b2c3d4e5f6", "pages": 12, "chunks": 84 }
```

**2. Ask a question**

```bash
curl -X POST http://127.0.0.1:8000/answer \
  -H "Content-Type: application/json" \
  -d '{"doc_id": "a1b2c3d4e5f6", "question": "What is the refund policy?"}'
```

```json
{
  "answer": "The refund policy allows returns within 30 days of purchase for unopened medication only.",
  "citations": [{ "page": 2, "chunk_id": "c-0003" }],
  "abstained": false
}
```

If the document doesn't support an answer:

```json
{
  "answer": "I couldn't find anything in this document that answers that question, so I'm not going to guess.",
  "citations": [],
  "abstained": true
}
```

Both endpoints are also explorable via the interactive Swagger UI at
`http://127.0.0.1:8000/docs`.

## Tests

```bash
pytest -q
```

Tests generate a small PDF on the fly (`tests/conftest.py`), so no fixture file is
needed. They cover: ingestion returns correct page/chunk counts, non-PDF uploads are
rejected, grounded questions get cited answers pointing at the right page, and an
out-of-scope question causes an abstention with no citations.

## Notes

- Storage is in-memory and per-process — restarting the server clears ingested
  documents. That matches the "real-time ingestion, no pre-baked index" requirement.
- The answer generator (`app/llm.py`) sits behind an `AnswerGenerator` interface. The
  default `MockAnswerGenerator` requires no API key and can't invent facts, since it
  only ever recombines sentences pulled from retrieved chunks. Swap in a real LLM call
  behind the same interface if you want one later.
- See [DESIGN.md](DESIGN.md) for chunking, retrieval, and abstention details.
