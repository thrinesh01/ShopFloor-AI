"""
text_splitter.py - Text Chunking Module.

Splits extracted page text from manufacturing documents (maintenance manuals,
quality inspection SOPs, safety procedures) into smaller overlapping chunks.
Each chunk preserves the source document filename and page number so that
the downstream RAG pipeline can cite where an answer came from.

Pipeline position:
    pdf_loader.py (page text)  -->  text_splitter.py (chunks)
    --> embeddings.py / retriever.py / rag.py
"""

from typing import List, Dict, Any


def split_text_into_chunks(
    pages: List[Dict[str, Any]],
    chunk_size: int = 500,
    overlap: int = 100
) -> List[Dict[str, Any]]:
    """
    Split every page's text into overlapping chunks.

    Each page dictionary from pdf_loader.py has this structure:
        {
            "source_document": "Manual.pdf",
            "page_number": 1,
            "text": "Long extracted text ..."
        }

    For each page, we slide a window across the text, producing chunks of
    approximately ``chunk_size`` characters with ``overlap`` characters of
    overlap between consecutive chunks. Empty pages are skipped.

    Args:
        pages: List of page dictionaries returned by pdf_loader.extract_text_from_pdf()
               or pdf_loader.load_all_pdfs().
        chunk_size: Maximum characters per chunk (default 500).
        overlap: Number of overlapping characters between adjacent chunks
                 (default 100). Must be smaller than chunk_size.

    Returns:
        A list of chunk dictionaries. Each dictionary contains:
            - "chunk_text": the extracted chunk string
            - "source_document": the PDF filename (preserved from page)
            - "page_number": 1-based page number (preserved from page)
            - "chunk_index": sequential index within the page (0, 1, 2, ...)

    Example:
        >>> pages = [
        ...     {"source_document": "Safety.pdf", "page_number": 2,
        ...      "text": "Lockout/Tagout procedure..."}
        ... ]
        >>> chunks = split_text_into_chunks(pages, chunk_size=500, overlap=100)
        >>> chunks[0]["chunk_text"]
        'Lockout/Tagout procedure...'
    """
    if chunk_size <= 0:
        print("[ERROR] chunk_size must be greater than 0.")
        return []

    if overlap < 0 or overlap >= chunk_size:
        print("[ERROR] overlap must be >= 0 and less than chunk_size.")
        return []

    chunks: List[Dict[str, Any]] = []

    for page in pages:
        source_document = page.get("source_document", "unknown.pdf")
        page_number = page.get("page_number", 0)
        text = page.get("text", "")

        # Skip empty pages (requirement: skip empty page text)
        if not text or text.strip() == "":
            continue

        total_length = len(text)
        start = 0
        chunk_index = 0

        # Slide across the text, creating overlapping chunks.
        # Each step moves forward by (chunk_size - overlap) characters,
        # which guarantees no text is lost between chunks.
        while start < total_length:
            end = start + chunk_size

            # Slice the chunk. Python slicing handles the case where end
            # exceeds the string length gracefully (returns to end of string).
            chunk_text = text[start:end]

            chunks.append({
                "chunk_text": chunk_text,
                "source_document": source_document,
                "page_number": page_number,
                "chunk_index": chunk_index,
            })

            chunk_index += 1

            # Move the window forward. We advance by (chunk_size - overlap)
            # so the next chunk overlaps the previous one by ``overlap`` chars.
            start += (chunk_size - overlap)

    return chunks
