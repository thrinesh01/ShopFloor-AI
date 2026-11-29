"""
rag.py - Grounded Answer Generation Module.

Generates concise, practical answers to supervisor questions using only the
retrieved document chunks as evidence. Answers are never invented -- if the
retrieved evidence does not contain the answer, the function returns a clear
"not found" message.

This module is the fifth step of the RAG pipeline:
    pdf_loader.py (page text)
      --> text_splitter.py (chunks)
        --> embeddings.py (vectors)
          --> retriever.py (similarity search)
            --> rag.py (answer generation)

It reuses retrieve_relevant_chunks() from retriever.py so that document
revision supersession (e.g., Rev04 excluding Rev03) is enforced before the
prompt is built.
"""

import os
from pathlib import Path
from typing import List, Dict, Any

from dotenv import load_dotenv
from google import genai

from app.retriever import retrieve_relevant_chunks

# The Google Gemini model used for answer generation.
ANSWER_MODEL = "gemini-3.8-flash"

# Location of the .env file (backend/.env) so we never rely on the
# current working directory being the backend folder.
ENV_FILE_PATH = Path(__file__).resolve().parent.parent / ".env"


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


def _build_prompt(query: str, evidence_chunks: List[Dict[str, Any]]) -> str:
    """
    Build a prompt that instructs the model to answer using only the
    provided evidence chunks.

    Args:
        query: The supervisor's question.
        evidence_chunks: List of retrieved chunk dictionaries, each with
                         'chunk_text', 'source_document', 'page_number'.

    Returns:
        A single prompt string ready to send to the model.
    """
    if not evidence_chunks:
        return (
            f"User question: {query}\n\n"
            "No relevant document chunks were retrieved for this question. "
            "Respond with exactly: 'The provided documents do not contain this information.'"
        )

    # Build numbered evidence blocks with citations
    evidence_lines = []
    for i, chunk in enumerate(evidence_chunks, 1):
        source = chunk.get("source_document", "unknown")
        page = chunk.get("page_number", "?")
        text = chunk.get("chunk_text", "").strip()
        evidence_lines.append(f"[{i}] Source: {source}, Page {page}\n{text}")

    evidence_block = "\n\n".join(evidence_lines)

    prompt = (
        "You are a manufacturing supervisor assistant. "
        "Answer the user's question using ONLY the document evidence below. "
        "Do NOT invent procedures, measurements, limits, or safety instructions. "
        "If the evidence does not contain the answer, respond with exactly: "
        "'The provided documents do not contain this information.'\n\n"
        f"User question: {query}\n\n"
        f"Document evidence:\n{evidence_block}\n\n"
        "Answer concisely and cite the source document and page number for each "
        "claim you make."
    )
    return prompt


def generate_answer(
    query: str,
    chunks: List[Dict[str, Any]],
    top_k: int = 5
) -> Dict[str, Any]:
    """
    Generate a grounded answer to a user's question using RAG.

    Steps:
    1. Call retrieve_relevant_chunks() to get the top_k most relevant chunks.
       (Revision-aware filtering inside the retriever ensures that outdated
       revisions such as QC-SOP-014 Rev03 are never used when Rev04 exists.)
    2. If no relevant chunks are returned, return the "not found" response.
    3. Build a prompt that includes only the retrieved document text as evidence.
    4. Call the Google GenAI SDK Interactions API to generate a concise answer.
    5. Return the answer along with source citations (filename + page number).

    Args:
        query: The supervisor's question string.
        chunks: List of embedded chunk dictionaries (as produced by
                generate_embeddings() in embeddings.py).
        top_k: Number of most relevant chunks to retrieve and use as evidence.

    Returns:
        A dictionary with keys:
            - "answer": The generated answer string, or
                        "The provided documents do not contain this information."
            - "sources": List of {"source_document", "page_number"} citations.
            - "evidence_chunks": The retrieved chunks used as evidence.

    Raises:
        RuntimeError: If the API key is missing, or if the request fails
                      (network, quota, rate limit, etc.). The message never
                      contains or exposes the API key.
    """
    # 1. Retrieve the most relevant chunks (revision-aware filtering happens
    #    inside retrieve_relevant_chunks()).
    evidence_chunks = retrieve_relevant_chunks(query, chunks, top_k=top_k)

    # 2. If nothing relevant was found, return the "not found" response.
    if not evidence_chunks:
        return {
            "answer": "The provided documents do not contain this information.",
            "sources": [],
            "evidence_chunks": [],
        }

    # 3. Build the prompt using ONLY the retrieved evidence.
    prompt = _build_prompt(query, evidence_chunks)

    # 4. Generate the answer using the Google GenAI SDK Interactions API.
    api_key = load_api_key()

    if api_key is None:
        raise RuntimeError(
            "Google GenAI API key (GEMINI_API_KEY) is not set in backend/.env. "
            "Without it, answers cannot be generated."
        )

    try:
        # Disable SDK retries (attempts=1) so 503/429 fail fast instead of looping ~130s.
        # http_options.timeout is in MILLISECONDS (30s cap per HTTP request); the
        # per-call timeout=30 below bounds the whole interactions call in seconds.
        client = genai.Client(
            api_key=api_key,
            http_options={"timeout": 30000, "retry_options": {"attempts": 1}},
        )

        interaction = client.interactions.create(
            model=ANSWER_MODEL,
            input=prompt,
            timeout=30,
        )

        # Guard against unsuccessful interactions before reading any text.
        status = getattr(interaction, "status", None)
        if status != "completed":
            errors = getattr(interaction, "errors", None)
            raise RuntimeError(
                "Gemini interaction did not complete successfully "
                f"(status={status!r}, errors={errors!r})."
            )

        # Extract the generated text. The Interaction object exposes the
        # generated text directly on output_text; fall back to the first
        # ModelOutputStep text content if output_text is ever missing.
        answer_text = getattr(interaction, "output_text", None)
        if not answer_text:
            for step in getattr(interaction, "steps", None) or []:
                if getattr(step, "type", None) == "model_output":
                    for content in getattr(step, "content", None) or []:
                        piece = getattr(content, "text", None)
                        if piece:
                            answer_text = piece
                            break
                if answer_text:
                    break

        answer_text = (answer_text or "").strip()
        if not answer_text:
            raise RuntimeError("The model returned an empty answer.")

    except RuntimeError:
        # Re-raise our own explicit status/empty-answer errors unchanged.
        raise
    except Exception as exc:
        # Raise a clear, generic error without leaking the API key.
        raise RuntimeError(
            "Failed to generate answer. Check your API key, network, "
            "and Gemini API quota."
        ) from exc

    # 5. Build the source citations from the evidence chunks.
    sources = []
    seen = set()
    for chunk in evidence_chunks:
        source = chunk.get("source_document", "unknown")
        page = chunk.get("page_number", "?")
        key = (source, page)
        if key not in seen:
            seen.add(key)
            sources.append({"source_document": source, "page_number": page})

    # If the model abstained (no answer found in the evidence), return no
    # sources. Keep evidence_chunks for internal use.
    if answer_text == "The provided documents do not contain this information.":
        sources = []

    return {
        "answer": answer_text,
        "sources": sources,
        "evidence_chunks": evidence_chunks,
    }
