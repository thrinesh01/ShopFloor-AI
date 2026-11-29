"""
embeddings.py - Vector Embedding Generation Module.

Generates dense numerical vector representations (embeddings) for text chunks
and supervisor queries using the Google GenAI (google-genai) SDK.

This module builds on pdf_loader.py and text_splitter.py:
    chunks (text + metadata)  -->  generate_embedding / generate_embeddings

It does NOT implement vector search or Gemini answer generation yet.
"""

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Any

from dotenv import load_dotenv
from google import genai

# The Google Gemini embedding model that is appropriate for retrieval.
EMBEDDING_MODEL = "gemini-embedding-001"

# Location of the .env file (backend/.env) so we never rely on the
# current working directory being the backend folder.
ENV_FILE_PATH = Path(__file__).resolve().parent.parent / ".env"

# Local on-disk cache for chunk embeddings so startup only calls the Gemini
# embedding API when the source documents actually change.
CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"
EMBEDDING_CACHE_PATH = CACHE_DIR / "embeddings_cache.json"
CACHE_VERSION = 1
EMBEDDING_MAX_ATTEMPTS = 3


def load_api_key() -> str | None:
    """
    Load the Google GenAI API key from the backend/.env file.

    Uses python-dotenv to read ``GEMINI_API_KEY``. The value is never
    logged or printed anywhere, keeping the secret safe.

    Returns:
        The stripped API key string, or None if it is not configured.
    """
    # load_dotenv() reads backend/.env into environment variables
    load_dotenv(dotenv_path=ENV_FILE_PATH)

    api_key = os.getenv("GEMINI_API_KEY")
    return api_key.strip() if api_key else None


def _compute_chunks_hash(chunks: List[Dict[str, Any]]) -> str:
    """
    Compute a stable SHA-256 hash for a list of chunks.

    The hash covers the text and citation metadata of every chunk, so the cache
    is automatically invalidated whenever a PDF is added, removed or edited
    (which changes the extracted page text).
    """
    hasher = hashlib.sha256()
    for chunk in chunks:
        hasher.update(str(chunk.get("source_document", "")).encode("utf-8"))
        hasher.update(b"|")
        hasher.update(str(chunk.get("page_number", "")).encode("utf-8"))
        hasher.update(b"|")
        hasher.update(str(chunk.get("chunk_index", "")).encode("utf-8"))
        hasher.update(b"|")
        hasher.update(str(chunk.get("chunk_text", "")).encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def load_embedding_cache(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]] | None:
    """
    Load previously generated embeddings from the local disk cache.

    Returns the cached list of embedded chunks only when the cache exists, was
    produced by the current cache version and matches the current chunk content
    exactly. Otherwise returns None so the caller regenerates the embeddings.
    """
    if not chunks or not EMBEDDING_CACHE_PATH.is_file():
        return None

    try:
        with EMBEDDING_CACHE_PATH.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[WARN] Could not read embedding cache: {exc}")
        return None

    if payload.get("version") != CACHE_VERSION:
        return None
    if payload.get("chunks_hash") != _compute_chunks_hash(chunks):
        return None

    cached_chunks = payload.get("chunks")
    if not isinstance(cached_chunks, list) or len(cached_chunks) != len(chunks):
        return None

    for cached_chunk in cached_chunks:
        vector = cached_chunk.get("embedding")
        if not isinstance(vector, list) or not vector:
            return None

    print(
        f"[INFO] Loaded {len(cached_chunks)} cached embeddings from "
        f"{EMBEDDING_CACHE_PATH}"
    )
    return cached_chunks


def save_embedding_cache(
    embedded_chunks: List[Dict[str, Any]],
    chunks_hash: str,
) -> None:
    """
    Persist embedded chunks to disk so the next startup can skip API calls.

    Failures are logged but never raised: a broken cache must not prevent the
    application from serving requests.
    """
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": CACHE_VERSION,
            "chunks_hash": chunks_hash,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "chunks": embedded_chunks,
        }
        temp_path = EMBEDDING_CACHE_PATH.with_suffix(".tmp")
        with temp_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, separators=(",", ":"))
        temp_path.replace(EMBEDDING_CACHE_PATH)
        print(
            f"[INFO] Saved {len(embedded_chunks)} embeddings to "
            f"{EMBEDDING_CACHE_PATH}"
        )
    except OSError as exc:
        print(f"[WARN] Could not write embedding cache: {exc}")


def generate_embedding(text: str) -> List[float]:
    """
    Generate a single embedding vector for ``text`` using the Google Gemini
    embedding model (gemini-embedding-001).

    Uses the modern google-genai SDK syntax:
        client.models.embed_content(model="gemini-embedding-001", contents=text)

    Args:
        text: The input text string to embed.

    Returns:
        A list of floats representing the embedding vector.

    Raises:
        RuntimeError: If the API key is missing, or if the request fails
                      (network, quota, rate limit, etc.).
    """
    api_key = load_api_key()

    if api_key is None:
        raise RuntimeError(
            "Google GenAI API key (GEMINI_API_KEY) is not set in backend/.env. "
            "Without it, embeddings cannot be generated."
        )

    try:
        # Create a GenAI client using the API key (never printed).
        # http_options.timeout is in MILLISECONDS: bound every request to 20s so a
        # stalled connection can never hang startup/indexing. Retries are disabled
        # (attempts=1) so a failing call surfaces immediately instead of looping.
        client = genai.Client(
            api_key=api_key,
            http_options={"timeout": 20000, "retry_options": {"attempts": 1}},
        )

        # Use the modern SDK syntax to embed the text.
        result = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=text,
        )

        # Extract the embedding vector: result.embeddings[0].values
        vector = result.embeddings[0].values

        # Convert to a plain list of floats for downstream use.
        return [float(value) for value in vector]

    except Exception as exc:
        # Raise a clear, generic error without leaking the API key.
        raise RuntimeError(
            "Failed to generate embedding. Check your API key, network, "
            "and Gemini API quota."
        ) from exc


def generate_embeddings(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Add embeddings to every chunk dictionary.

    Embeddings are persisted to a local JSON cache (backend/.cache/
    embeddings_cache.json). On subsequent runs the cached vectors are reused
    when the source chunks are unchanged, so the Gemini embedding API is only
    called when documents are added or edited.

    Takes a list of chunk dictionaries (as produced by split_text_into_chunks)
    and enriches each entry by appending an "embedding" field containing the
    dense vector returned by generate_embedding(). Original metadata
    (source_document, page_number, chunk_index) is preserved unchanged.

    Args:
        chunks: List of chunk dictionaries. Each must contain at least
                 'chunk_text', 'source_document', 'page_number', 'chunk_index'.

    Returns:
        A new list of chunk dictionaries, each augmented with an "embedding"
        key holding the corresponding vector list.
    """
    if not chunks:
        return []

    chunks_hash = _compute_chunks_hash(chunks)

    # Fast path: reuse vectors generated in a previous run for identical chunks.
    cached_chunks = load_embedding_cache(chunks)
    if cached_chunks is not None:
        return cached_chunks

    result = []
    total = len(chunks)
    for index, chunk in enumerate(chunks, 1):
        chunk_with_embedding = chunk.copy()
        last_error: Exception | None = None

        for attempt in range(1, EMBEDDING_MAX_ATTEMPTS + 1):
            try:
                chunk_with_embedding["embedding"] = generate_embedding(
                    chunk["chunk_text"]
                )
                last_error = None
                break
            except RuntimeError as exc:
                last_error = exc
                if attempt < EMBEDDING_MAX_ATTEMPTS:
                    wait_seconds = attempt * 2
                    print(
                        f"[WARN] Embedding chunk {index}/{total} failed "
                        f"(attempt {attempt}/{EMBEDDING_MAX_ATTEMPTS}); "
                        f"retrying in {wait_seconds}s..."
                    )
                    time.sleep(wait_seconds)

        if last_error is not None:
            raise last_error

        result.append(chunk_with_embedding)
        print(f"[INFO] Embedded chunk {index}/{total}")

    save_embedding_cache(result, chunks_hash)
    return result
