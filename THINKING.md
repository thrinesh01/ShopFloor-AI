# Thinking & Architectural Design Notes: ShopFloor AI Assistant

## 1. Problem Context & Objectives
Shop-floor supervisors in manufacturing plants operate in high-stakes environments where accurate procedure execution is critical for:
- **Worker Safety:** Adherence to Lockout/Tagout (LOTO) and chemical safety SOPs.
- **Machine Health:** Proper preventive and corrective maintenance.
- **Quality Assurance:** Compliance with inspection standards and tolerances.

In this context, an AI assistant that hallucinates or guesses is dangerous. The system must prioritize grounded accuracy over creativity.

---

## 2. Key Architecture Decisions

### A. RAG (Retrieval-Augmented Generation) Pipeline
1. **Document Ingestion (`pdf_loader.py`):**
   - Use PyMuPDF (`fitz`) for rapid, high-fidelity text extraction.
   - Retain document name and page number for every page.

2. **Chunking Strategy (`text_splitter.py`):**
   - Split page text into overlapping chunks (e.g., 500 characters with 50-character overlap).
   - Carry metadata (`source_document`, `page_number`, `chunk_id`) with every chunk so citations are always available.

3. **Embedding Generation (`embeddings.py`):**
   - Use Google Gemini embedding model `gemini-embedding-001` to create high-dimensional semantic representations of chunks.

4. **Retrieval (`retriever.py`):**
   - Compute cosine similarity between the query embedding and chunk vectors.
   - Return top-k relevant chunks (e.g., top 3) along with similarity scores.

5. **Grounded Generation & Guardrails (`rag.py`):**
   - Build a constrained prompt for Google Gemini:
     - Supply the retrieved chunks as context.
     - Strict instruction: *"Answer strictly using the provided context. If the answer cannot be found in the context, explicitly respond: 'The requested information is not available in the provided documentation.' Do not extrapolate or guess."*
   - Return both the generated answer and the source references.

### B. Minimalist & Transparent Frontend
- Vanilla HTML/CSS/JavaScript with no build steps or heavy dependencies.
- Displays questions, answers, and source document tags (Document Name, Page #) cleanly.

---

## 3. Current Implementation Status & Operational Notes

The RAG pipeline is implemented end-to-end:

1. Document ingestion (`pdf_loader.py`): PyMuPDF extracts text and keeps source metadata.
2. Chunking (`text_splitter.py`): page text is split into overlapping chunks with metadata.
3. Embedding generation (`embeddings.py`): Google Gemini embedding model `gemini-embedding-001`.
4. Retrieval (`retriever.py`): cosine similarity search; superseded revision filtering before top‑k.
5. Grounded answer generation (`rag.py`): Gemini uses retrieved evidence in a constrained prompt; returns not‑found when no evidence; generic RuntimeError on failures.

Operational behaviour:
- Embeddings are cached locally in `backend/.cache/embeddings_cache.json` keyed by a content hash; the cache is reused when chunks are unchanged and regenerated when they change.
- The Google GenAI client is configured with bounded per‑request timeouts and retries disabled so transient 503/429 errors fail fast rather than looping.
- `lifespan` in `main.py` loads documents once and catches preparation failures; `/api/health` reflects readiness and counts; `/api/ask` validates questions and returns answer/sources or the required not‑found message.

No further implementation steps are required at this time.
