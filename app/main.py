from __future__ import annotations

import logging
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from pypdf.errors import PdfReadError

from app import config
from app.chunker import chunk_pages
from app.embeddings import build_default_embedder
from app.llm import MockAnswerGenerator
from app.pdf_parser import extract_pages
from app.schemas import AnswerRequest, AnswerResponse, Citation, IngestResponse
from app.store import Chunk, DocumentRecord, DocumentStore
from app.vectorstore import top_k

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("onerx")

app = FastAPI(title="OneRx PDF QA", version="0.1.0")

_embedder = build_default_embedder()
_generator = MockAnswerGenerator()
_store = DocumentStore()

ABSTAIN_MESSAGE = (
    "I couldn't find anything in this document that answers that question, "
    "so I'm not going to guess."
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "embedder": _embedder.name}


@app.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile = File(...)) -> IngestResponse:
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf") and file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Only PDF uploads are supported.")

    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(pdf_bytes) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=400, detail=f"File exceeds {config.MAX_UPLOAD_MB}MB limit.")

    try:
        pages = extract_pages(pdf_bytes)
    except PdfReadError as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse PDF: {exc}") from exc

    if not any(p.strip() for p in pages):
        raise HTTPException(
            status_code=422,
            detail="No extractable text found in this PDF (scanned/image-only PDFs aren't supported).",
        )

    raw_chunks = chunk_pages(pages, config.CHUNK_SIZE_WORDS, config.CHUNK_OVERLAP_WORDS)
    if not raw_chunks:
        raise HTTPException(status_code=422, detail="Document produced no chunks after processing.")

    doc_id = uuid.uuid4().hex[:12]
    chunks = [
        Chunk(chunk_id=f"c-{i:04d}", doc_id=doc_id, page=rc.page, text=rc.text)
        for i, rc in enumerate(raw_chunks)
    ]
    embeddings = _embedder.embed([c.text for c in chunks])

    record = DocumentRecord(
        doc_id=doc_id,
        filename=filename,
        pages=len(pages),
        chunks=chunks,
        embeddings=embeddings,
        embedder_name=_embedder.name,
    )
    _store.put(record)

    logger.info(
        "ingested doc_id=%s pages=%d chunks=%d embedder=%s",
        doc_id, len(pages), len(chunks), _embedder.name,
    )
    return IngestResponse(doc_id=doc_id, pages=len(pages), chunks=len(chunks))


@app.post("/answer", response_model=AnswerResponse)
async def answer(req: AnswerRequest) -> AnswerResponse:
    record = _store.get(req.doc_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Unknown doc_id '{req.doc_id}'. Ingest a PDF first.")

    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    query_vec = _embedder.embed([question])[0]
    hits = top_k(record.embeddings, query_vec, config.ANSWER_TOP_K)

    if not hits or hits[0][1] < _embedder.min_similarity:
        return AnswerResponse(answer=ABSTAIN_MESSAGE, citations=[], abstained=True)

    retrieved_chunks = [record.chunks[i] for i, _score in hits]
    generated = _generator.generate(question, retrieved_chunks)

    if not generated.grounded or not generated.text.strip():
        return AnswerResponse(answer=ABSTAIN_MESSAGE, citations=[], abstained=True)

    citations = [Citation(page=c.page, chunk_id=c.chunk_id) for c in generated.citations]
    return AnswerResponse(answer=generated.text, citations=citations, abstained=False)
