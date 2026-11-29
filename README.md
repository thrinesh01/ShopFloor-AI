# ShopFloor AI Assistant

A Retrieval-Augmented Generation (RAG) assistant designed for manufacturing plant shop-floor supervisors. The application enables supervisors to ask questions and receive accurate, grounded answers extracted from machine maintenance manuals, quality inspection SOPs, and safety procedures in PDF format.

---

## Project Scenario

In an active manufacturing plant, supervisors need fast, dependable access to critical operational instructions. Guesswork can lead to equipment damage, safety violations, or production downtime.

**Key Requirements:**
- **Grounded Answers:** Answers must be based strictly on indexed PDF documentation.
- **Source Attribution:** Every response must cite the source document and page number.
- **No Hallucinations:** If information is missing from the documentation, the assistant must clearly state that the answer is not available rather than guessing.

---

## Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| **Backend Framework** | FastAPI (Python) | High-performance async REST API |
| **PDF Extraction** | PyMuPDF (`fitz`) | Fast and accurate text & metadata extraction from PDFs |
| **Embeddings & LLM** | Google Gemini API | Generating vector embeddings and context-grounded answers |
| **Vector Search** | Vector Similarity (NumPy / Cosine Similarity) | Matching supervisor queries with relevant document chunks |
| **Frontend UI** | HTML5, CSS3, Vanilla JavaScript | Responsive, lightweight interface with zero build dependencies |

---

## Project Structure

```text
ShopFloor-AI/
├── backend/
│   ├── app/
│   │   ├── __init__.py          # Python package marker
│   │   ├── main.py              # FastAPI application entry point & API routes
│   │   ├── pdf_loader.py        # PDF text and metadata extraction with PyMuPDF
│   │   ├── text_splitter.py     # Text chunking with metadata retention
│   │   ├── embeddings.py        # Embedding generation using Google Gemini
│   │   ├── retriever.py         # Vector similarity search across stored chunks
│   │   └── rag.py               # Grounded answer generation with Gemini LLM
│   ├── documents/               # Directory for plant PDFs (manuals, SOPs, etc.)
│   ├── tests/                   # Repeatable retriever, RAG and frontend tests
│   ├── .env.example             # Template for environment variables (API keys)
│   └── requirements.txt         # Python project dependencies
├── frontend/
│   ├── index.html               # Web interface for asking questions
│   ├── style.css                # Clean industrial UI styling
│   └── script.js                # Frontend client logic and API integration
├── .gitignore                   # Excludes virtual envs, secrets, and cache
├── README.md                    # Project overview and setup guide
└── THINKING.md                  # Architectural rationale and design decisions
```

---

## Getting Started

### 1. Prerequisites
- Python 3.10 or higher
- A Google Gemini API key from [Google AI Studio](https://aistudio.google.com/)
- A modern web browser

### 2. Environment Setup
1. Create a virtual environment inside the backend folder:
   ```bash
   python -m venv backend/venv
   ```
2. Activate the virtual environment:
   - **Windows:** `backend\venv\Scripts\activate`
   - **macOS/Linux:** `source backend/venv/bin/activate`
3. Install dependencies:
   ```bash
   pip install -r backend/requirements.txt
   ```
4. Configure your Gemini API key:
   - Copy `backend/.env.example` to `backend/.env`
   - Replace `YOUR_GEMINI_API_KEY` with a valid key from Google AI Studio:
     ```env
     GEMINI_API_KEY=YOUR_GEMINI_API_KEY
     ```
   A valid Gemini API key is required for embedding generation and answer generation.

### 3. Running the Application
1. Start the FastAPI backend **from the backend directory**:
   ```bash
   cd backend
   uvicorn app.main:app --reload --port 8000
   ```
2. Open `http://127.0.0.1:8000` in your browser. The backend serves the frontend files at `/`.

### 4. API Endpoints
- `GET /api/health` – reports readiness and loaded document/page/chunk counts.
- `POST /api/ask` – accepts `{"question": "..."}` and returns `{"answer": "...", "sources": [{"source_document": "...", "page_number": ...}]}`.
- `GET /` – serves `frontend/index.html`; `/style.css` and `/script.js` are served as static assets.

### 5. RAG Workflow
1. On startup, PDFs in `backend/documents/` are loaded and split into overlapping chunks that retain document name and page number.
2. Chunks are embedded with the Gemini embedding model and cached in `backend/.cache/embeddings_cache.json`; the cache is reused when the source chunks are unchanged.
3. A supervisor question is embedded and compared against the cached chunk vectors using cosine similarity.
4. Superseded document revisions are filtered out before the top chunks are selected.
5. The retrieved chunks are passed to Gemini as the only evidence for a grounded answer; source citations are returned with the answer.
6. If the evidence does not contain the answer, the assistant returns the required not‑found message rather than guessing.

---

## Important Rules & Security
- Never commit the `.env` file or hardcode your API key into source files.
- The `.gitignore` file is preconfigured to protect credentials and caches.
