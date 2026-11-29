"""
main.py - Entry point for the ShopFloor AI Assistant FastAPI application.

Wires the RAG pipeline into a web service:

    pdf_loader.py --> text_splitter.py --> embeddings.py
        --> retriever.py --> rag.py --> FastAPI endpoints

On application startup, every PDF in backend/documents/ is loaded, split
into chunks and embedded ONCE. The prepared chunks stay in memory, so each
question is answered without reprocessing the PDFs.

Endpoints:
    POST /api/ask     - ask a question, get a grounded answer + sources
    GET  /api/health  - readiness / document-load status
    GET  /            - the existing frontend (static files)

Run from the backend folder (0.0.0.0 makes it reachable from other devices
on the same Wi-Fi):

    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.pdf_loader import load_all_pdfs
from app.text_splitter import split_text_into_chunks
from app.embeddings import generate_embeddings
from app.rag import generate_answer

# backend/documents/ - the folder scanned once at startup
DOCUMENTS_DIR = Path(__file__).resolve().parent.parent / "documents"

# ../frontend - the static UI served at the root URL
FRONTEND_DIR = Path(__file__).resolve().parent.parent.parent / "frontend"

# Simple in-memory store shared by the startup task and the request handlers.
app_state = {
    "chunks": [],           # embedded chunks, ready for retrieve_relevant_chunks()
    "documents_loaded": 0,  # number of UNIQUE PDF files loaded at startup
    "pages_loaded": 0,      # total number of pages across those PDFs
    "ready": False,         # True once the chunks are embedded and available
}


def prepare_documents() -> None:
    """
    Load, chunk and embed every PDF exactly once.

    This runs on application startup only. The resulting embedded chunks are
    kept in app_state so that /api/ask never reprocesses the PDFs.
    """
    pages = load_all_pdfs(str(DOCUMENTS_DIR))
    chunks = split_text_into_chunks(pages)
    embedded_chunks = generate_embeddings(chunks)

    # Count unique PDF filenames (one PDF may span several pages).
    unique_documents = {page.get("source_document") for page in pages}

    app_state["chunks"] = embedded_chunks
    app_state["documents_loaded"] = len(unique_documents)
    app_state["pages_loaded"] = len(pages)
    app_state["ready"] = True


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Run the one-time document preparation before serving requests."""
    logger = logging.getLogger(__name__)
    print("[INFO] Startup: loading PDFs and generating embeddings (once)...")
    try:
        prepare_documents()
        print(f"[INFO] Startup complete: {len(app_state['chunks'])} chunks ready.")
    except Exception as exc:
        logger.exception("Document preparation failed: %s", exc)
        app_state["ready"] = False
        print(f"[ERROR] Failed to load documents: {exc}")

    yield  # the application runs here

    # Cleanup: release the in-memory chunks on shutdown
    app_state["chunks"] = []
    app_state["documents_loaded"] = 0
    app_state["ready"] = False
    print("[INFO] Shutdown: released prepared chunks.")


app = FastAPI(
    title="ShopFloor AI Assistant API",
    description="RAG-powered assistant for manufacturing plant manuals, SOPs, and safety procedures.",
    version="0.1.0",
    lifespan=lifespan,
)

# Enable CORS so the HTML/JS frontend can communicate with the backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust in production environments
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    """JSON body for POST /api/ask."""
    question: str = Field(..., min_length=1, description="The supervisor's question.")


@app.get("/api/health")
def health_check() -> dict:
    """
    Report whether the application is ready and documents have loaded.

    Returns:
        A dict with:
            - "status": "ready" or "loading"
            - "documents_loaded": number of unique PDF files loaded at startup
            - "pages_loaded": total number of pages across those PDFs
            - "chunks_embedded": number of embedded chunks available
    """
    return {
        "status": "ready" if app_state["ready"] else "loading",
        "documents_loaded": app_state["documents_loaded"],
        "pages_loaded": app_state["pages_loaded"],
        "chunks_embedded": len(app_state["chunks"]),
    }


@app.post("/api/ask")
def ask_question(request: AskRequest) -> dict:
    """
    Answer a user's question using the prepared chunks.

    The question is passed to generate_answer(), which retrieves the 5 most
    relevant chunks and asks Gemini to answer using only that evidence.

    Returns:
        A dict with:
            - "answer": the generated answer (or the "not found" message)
            - "sources": list of {"source_document", "page_number"} citations

    Raises:
        HTTPException 400: empty or whitespace-only question
        HTTPException 503: application still loading, or the Gemini API
                           failed (generic message, never the API key)
        HTTPException 500: any other unexpected error (generic message)
    """
    question = request.question.strip()
    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty or whitespace only.",
        )

    if not app_state["ready"]:
        raise HTTPException(
            status_code=503,
            detail="Application is still preparing documents. Try again shortly.",
        )

    try:
        result = generate_answer(question, app_state["chunks"], top_k=5)
    except RuntimeError as exc:
        # rag.py already raises generic, secret-free messages (e.g. API key
        # missing, network/quota problems). Forward them as-is.
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception:
        # Anything else: hide internals from the client.
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while generating the answer.",
        ) from None

    return {
        "answer": result["answer"],
        "sources": result["sources"],
    }


# Serve the existing frontend files at the root URL (e.g. / and /style.css).
# Mounted last so the /api routes above keep priority.
if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
else:
    @app.get("/")
    def read_root() -> dict:
        """Fallback root endpoint when the frontend folder is missing."""
        return {
            "status": "online",
            "message": "Frontend folder not found; API only.",
        }
