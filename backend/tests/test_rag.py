"""
Full-pipeline test for rag.py.

Everything is REAL except the final Gemini generate_content call, which is
stubbed because the generation endpoint is currently returning 503 in this
environment. The following run for real:
  - PDF loading, chunking, embedding (real Gemini embedding API)
  - retrieve_relevant_chunks() incl. revision supersession filtering
  - prompt construction from retrieved evidence only
  - source citation extraction (filename + page number)
  - the empty-evidence "not found" path
  - the live API error path (unpatched client -> RuntimeError, no key leak)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pdf_loader import load_all_pdfs
from app.text_splitter import split_text_into_chunks
from app.embeddings import generate_embeddings
import app.rag as rag_module

real_genai = rag_module.genai  # save original for the live-error test below

# --- Stub ONLY the final Gemini model call ---------------------------------
class _FakeInteraction:
    def __init__(self, text):
        self.status = "completed"
        self.errors = None
        self.output_text = text


class _FakeInteractions:
    def create(self, model, input, timeout):
        # Prove the prompt really carries the question + retrieved evidence
        assert "User question:" in input, "prompt missing question"
        assert "Document evidence:" in input, "prompt missing evidence"
        assert "[1] Source:" in input, "prompt missing citation format"
        cited = [ln for ln in input.split("\n") if ln.startswith("[") and "Source:" in ln]
        return _FakeInteraction("STUBBED ANSWER. Evidence cited:\n" + "\n".join(cited))


class _FakeClient:
    def __init__(self, api_key=None, **kwargs):
        self.interactions = _FakeInteractions()

import types
fake_genai = types.SimpleNamespace(Client=_FakeClient)
rag_module.genai = fake_genai  # patch only rag.py's reference for this test

# --- Real pipeline ----------------------------------------------------------
pages = load_all_pdfs(str(Path(__file__).resolve().parents[1] / "documents"))
chunks = split_text_into_chunks(pages)
embedded = generate_embeddings(chunks)
print(f"Embedded {len(embedded)} chunks from {len(pages)} pages\n")

test_queries = [
    "What is the recommended coolant concentration?",
    "What happens if the supplier MTC is missing?",
    "What is the annual electricity consumption of the TX-200?",
]

for query in test_queries:
    print("=" * 60)
    print(f"QUERY: {query}")
    print("=" * 60)

    result = rag_module.generate_answer(query, embedded, top_k=5)

    print("ANSWER:")
    print(result["answer"])
    print(f"\nSOURCES ({len(result['sources'])}):")
    for s in result["sources"]:
        print(f"  - {s['source_document']} (page {s['page_number']})")

    rev03 = [c for c in result["evidence_chunks"] if "Rev03" in c["source_document"]]
    print(f"\nEVIDENCE CHUNKS: {len(result['evidence_chunks'])} | Rev03 in evidence: {len(rev03)}")
    for i, c in enumerate(result["evidence_chunks"], 1):
        print(f"  [{i}] {c['source_document']} p.{c['page_number']} sim={c['similarity_score']:.4f}")
    print()

# --- Empty-evidence "not found" path (no API call) --------------------------
print("=" * 60)
print("EMPTY-EVIDENCE PATH")
print("=" * 60)
empty = rag_module.generate_answer("What is the recommended coolant concentration?", [], top_k=5)
print("answer:", empty["answer"])
print("sources:", empty["sources"])
assert empty["answer"] == "The provided documents do not contain this information."
print("PASS: empty evidence returns the required not-found message\n")

# --- Live API error path (real client, endpoint currently 503) --------------
print("=" * 60)
print("LIVE API ERROR PATH (real genai.Client, endpoint currently 503)")
print("=" * 60)
rag_module.genai = real_genai  # restore the real SDK client
try:
    rag_module.generate_answer("What is the recommended coolant concentration?", embedded, top_k=5)
    print("UNEXPECTED: live call succeeded")
except RuntimeError as exc:
    msg = str(exc)
    print(f"RuntimeError raised as expected: {msg}")
    assert "GEMINI_API_KEY" not in msg, "FAIL: error message leaked the API key"
    assert "api_key" not in msg.lower(), "FAIL: error message leaked the API key"
    print("PASS: API error handled without exposing the API key")