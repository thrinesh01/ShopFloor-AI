"""
retriever.py - Vector Search and Document Retrieval Module.

Stores chunk embeddings and performs cosine similarity search to retrieve the
most relevant document chunks matching a supervisor's question.

This module is the fourth step of the RAG pipeline:
    pdf_loader.py (page text)
      --> text_splitter.py (chunks)
        --> embeddings.py (vectors)
          --> retriever.py (similarity search)
            --> rag.py (answer generation)

It preserves source_document, page_number and chunk_index so that downstream
modules can always cite where an answer came from.
"""

import re
from typing import List, Dict, Any

import numpy as np

from app.embeddings import generate_embedding


def cosine_similarity(vector_a: List[float], vector_b: List[float]) -> float:
    """
    Compute the cosine similarity between two vectors.

    Cosine similarity measures the cosine of the angle between two vectors.
    The result is a value between -1 and 1, where:
        - 1.0 means the vectors point in the same direction (very similar)
        - 0.0 means they are orthogonal (no similarity)
        - -1.0 means they point in opposite directions (very different)

    For text embeddings, similarity is typically positive and close to 1.0
    for related content.

    Args:
        vector_a: First embedding vector as a list of floats.
        vector_b: Second embedding vector as a list of floats.

    Returns:
        A float between -1.0 and 1.0 representing the cosine similarity.

    Raises:
        ValueError: If the vectors are empty or have different lengths.
    """
    # Safety check: both vectors must exist and have the same length
    if not vector_a or not vector_b:
        raise ValueError("Cannot compute cosine similarity with empty vectors.")
    if len(vector_a) != len(vector_b):
        raise ValueError(
            f"Vectors must have the same length. "
            f"Got {len(vector_a)} and {len(vector_b)}."
        )

    # Convert to numpy arrays for fast dot product and norm calculation
    arr_a = np.array(vector_a, dtype=np.float64)
    arr_b = np.array(vector_b, dtype=np.float64)

    # Dot product of the two vectors
    dot_product = np.dot(arr_a, arr_b)

    # Euclidean norm (magnitude) of each vector
    norm_a = np.linalg.norm(arr_a)
    norm_b = np.linalg.norm(arr_b)

    # Avoid division by zero if a vector has zero magnitude
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    # Cosine similarity formula: (a . b) / (||a|| * ||b||)
    similarity = dot_product / (norm_a * norm_b)

    # Return as a plain Python float
    return float(similarity)


def retrieve_relevant_chunks(
    query: str,
    chunks: List[Dict[str, Any]],
    top_k: int = 5
) -> List[Dict[str, Any]]:
    """
    Find the top_k most relevant chunks for a given query.

    Steps:
    1. Generate an embedding for the query string using generate_embedding().
    2. For each chunk that has a valid embedding, compute cosine similarity
       between the query embedding and the chunk embedding.
    3. Sort the chunks by similarity score (highest first).
    4. Return the top_k chunks, each enriched with a "similarity_score" field.

    The returned chunks preserve their original metadata:
        - source_document
        - page_number
        - chunk_index
        - chunk_text
        - embedding

    Args:
        query: The supervisor's question as a string.
        chunks: List of chunk dictionaries, each containing at least
                'chunk_text', 'source_document', 'page_number', 'chunk_index',
                and an 'embedding' vector (list of floats).
        top_k: Number of most relevant chunks to return (default 5).

    Returns:
        A list of chunk dictionaries sorted by similarity score (descending),
        each with an added "similarity_score" field. Chunks without a valid
        embedding are skipped.

    Raises:
        RuntimeError: If the query embedding cannot be generated (e.g., no
                      API key).
    """

    def _filter_superseded_revisions(chunks):
        """
        Filter out superseded document revisions.

        For documents whose filenames contain a revision marker like ``Rev03`` or
        ``Rev04``, keep only chunks from the highest revision number when multiple
        exist. This implements QC-SOP-014 Rev04 superseding Rev03 for incoming
        material inspection questions.

        Example:
            - Chunks from ``QC-SOP-014_Rev03_Incoming_Material_Inspection.pdf``
              are discarded if a chunk from ``QC-SOP-014_Rev04_Incoming_Material_Inspection.pdf``
              exists.
            - If no Rev04 chunk exists, all chunks from Rev03 remain (fallback).

        Args:
            chunks: List of chunk dictionaries, each containing at least
                     'source_document', 'chunk_text', 'page_number',
                     'chunk_index', and an 'embedding' vector (list of floats).

        Returns:
            A filtered list of chunks with superseded revisions removed.
        """
        if not chunks:
            return []

        # Regex to capture the revision number inside parentheses in the filename,
        # e.g., "_Rev03_" -> group(1) = "03"
        revision_pattern = re.compile(r'_Rev(\d+)')

        versioned_groups = {}   # base_name -> {revision_num: [chunks]}
        non_versioned = []      # chunks without a revision marker

        for chunk in chunks:
            source_doc = chunk.get('source_document', '')
            if not source_doc:
                non_versioned.append(chunk)
                continue

            match = revision_pattern.search(source_doc)
            if match:
                rev_num = int(match.group(1))
                # Strip the _RevNN part to get the base document name
                base_name = revision_pattern.sub('', source_doc)
                base_name = re.sub(r'_+', '_', base_name).strip('_')
                versioned_groups.setdefault(base_name, {}).setdefault(rev_num, []).append(chunk)
            else:
                non_versioned.append(chunk)

        # Start with non-versioned chunks (documents without any revision suffix)
        filtered = list(non_versioned)

        # For each versioned document, keep only the highest revision
        for base_name, revisions in versioned_groups.items():
            if not revisions:
                continue
            max_rev = max(revisions.keys())
            filtered.extend(revisions[max_rev])

        return filtered

    # Safety check: if there are no chunks, return an empty list
    if not chunks:
        return []

    # 1. Generate the query embedding (raises RuntimeError if no API key)
    query_embedding = generate_embedding(query)

    # 1.5. Filter out superseded document revisions
    #     (e.g., if Rev04 exists, exclude Rev03 chunks from retrieval)
    chunks = _filter_superseded_revisions(chunks)

    # 2. Compute similarity for every chunk that has a valid embedding
    scored_chunks: List[Dict[str, Any]] = []

    for chunk in chunks:
        # Skip chunks that do not have an embedding field
        chunk_embedding = chunk.get("embedding")
        if chunk_embedding is None:
            continue

        # Skip chunks with empty or zero-length embeddings
        if not chunk_embedding or len(chunk_embedding) == 0:
            continue

        # Compute the cosine similarity between the query and this chunk
        similarity_score = cosine_similarity(query_embedding, chunk_embedding)

        # Create a copy of the chunk and add the similarity score
        scored_chunk = chunk.copy()
        scored_chunk["similarity_score"] = similarity_score
        scored_chunks.append(scored_chunk)

    # 3. Sort the scored chunks by similarity score, highest first
    scored_chunks.sort(key=lambda c: c["similarity_score"], reverse=True)

    # 4. Return the top_k chunks
    return scored_chunks[:top_k]
