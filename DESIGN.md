# Design

## Chunking

PDF text is extracted per page (`pypdf`), then each page is split into overlapping
word-count windows: 180 words per chunk, 40-word overlap (`app/chunker.py`,
configurable via `CHUNK_SIZE_WORDS` / `CHUNK_OVERLAP_WORDS`). Chunking never crosses a
page boundary, so every chunk has exactly one page number — that's what makes citation
unambiguous. Overlap keeps sentences that straddle a window boundary intact in at
least one chunk. Word count (not tokens) keeps chunk size independent of the embedding
model's tokenizer.

## Embeddings & vector store

Embeddings are local, so the service runs with no API key and no network dependency
at answer time. Two implementations sit behind one `Embedder` interface
(`app/embeddings.py`):

- **Primary**: `sentence-transformers` (`all-MiniLM-L6-v2`), dense semantic vectors.
- **Fallback**: a stateless scikit-learn `HashingVectorizer` (sparse term-frequency,
  L2-normalized) if `sentence-transformers` isn't installed or its model can't be
  loaded (e.g. no network on first run). No fitting step, so it needs no persistence.

`build_default_embedder()` tries the semantic model first and falls back
automatically — the service never fails to start over an embedding backend.

The vector store is a plain in-memory NumPy matrix per document
(`app/store.py`, `app/vectorstore.py`). All embeddings are L2-normalized, so cosine
similarity is a dot product — retrieval is `argpartition` over that matrix. This is
real-time by construction: `/ingest` parses, chunks, embeds, and stores on the
request; there is no pre-built index to load.

## Grounding

`/answer` retrieves the top-k (default 5) chunks by cosine similarity, then hands
*only those chunks* to the answer generator (`app/llm.py`). The generator sits behind
an `AnswerGenerator` interface so a real LLM call can be swapped in later without
touching retrieval or the API layer. The default `MockAnswerGenerator` needs no API
key and is extractive by construction: it splits retrieved chunks into sentences,
scores each sentence by keyword overlap with the question, and returns the top-scoring
sentences verbatim. Because it only ever recombines existing sentences from retrieved
chunks — never generates new text — it cannot invent facts. Every sentence keeps the
`chunk_id`/`page` of the chunk it came from, which becomes its citation, so citations
are exact, not inferred after the fact.

## Abstention

Two independent checks gate an answer; either one can trigger abstention
(`abstained: true`, fixed safe message, no citations):

1. **Retrieval-strength check.** If the best-matching chunk's similarity score is
   below a threshold (`ANSWER_MIN_SIMILARITY_ST` / `_HASH`, tuned per embedder since
   dense and sparse scores live on different scales), the question is treated as
   out-of-scope and the generator is never even called.
2. **Grounding check.** If retrieval passes but no sentence in the retrieved chunks
   shares any keyword with the question, the extractive generator returns nothing
   grounded, and the route abstains rather than returning an empty or generic answer.

This two-layer design means abstention doesn't depend on the LLM "deciding" to say
"I don't know" (which a real model can get wrong) — it's enforced structurally by the
retrieval score and the extractive generator's inability to produce ungrounded text.

## Trade-offs (given the timebox)

- Extractive answers are less fluent than a real LLM would produce, but every word is
  traceable to the source PDF — the safer failure mode for a grounding exercise.
- In-memory storage means no persistence across restarts; acceptable for a real-time,
  session-scoped ingestion service, and easy to swap for FAISS/Chroma/pgvector later
  since the store is already behind a small interface.
- Scanned/image-only PDFs aren't OCR'd — `/ingest` returns 422 if no page yields
  extractable text.
