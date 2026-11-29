"""
Test script for retriever.py
Loads PDFs, splits into chunks, generates embeddings, and runs 3 queries.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pdf_loader import load_all_pdfs
from app.text_splitter import split_text_into_chunks
from app.embeddings import generate_embeddings
from app.retriever import retrieve_relevant_chunks

# 1. Load PDFs
print("=== LOADING PDFs ===")
pages = load_all_pdfs(str(Path(__file__).resolve().parents[1] / "documents"))
print(f"Total pages: {len(pages)}\n")

# 2. Split into chunks
print("=== SPLITTING INTO CHUNKS ===")
chunks = split_text_into_chunks(pages)
print(f"Total chunks: {len(chunks)}\n")

# 3. Generate embeddings (real API call)
print("=== GENERATING EMBEDDINGS (real Gemini API) ===")
embedded_chunks = generate_embeddings(chunks)
print(f"Embedded chunks: {len(embedded_chunks)}\n")

# 4. Run test queries
test_queries = [
    "What is the recommended coolant concentration?",
    "What is the sampling requirement for a lot of 200 pieces?",
    "What happens if the supplier MTC is missing?"
]

for query in test_queries:
    print(f"\n=== QUERY: {query} ===")
    results = retrieve_relevant_chunks(query, embedded_chunks, top_k=5)

    if not results:
        print("No results found.")
        continue

    for i, chunk in enumerate(results, 1):
        print(f"\n--- Result {i} ---")
        print(f"Source:       {chunk['source_document']}")
        print(f"Page:         {chunk['page_number']}")
        print(f"Chunk index:  {chunk['chunk_index']}")
        print(f"Similarity:   {chunk['similarity_score']:.4f}")
        print(f"Text preview: {chunk['chunk_text'][:120]}...")

print("\n=== DONE ===")