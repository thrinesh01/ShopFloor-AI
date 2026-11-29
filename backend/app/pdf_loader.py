"""
pdf_loader.py - PDF Document Ingestion Module.

Responsible for extracting text content and metadata (e.g., page numbers,
file names) from PDF documents (maintenance manuals, quality inspection SOPs,
safety procedures) using PyMuPDF (fitz).

This module is the first step of the RAG pipeline:
    PDF file -> page-by-page text -> list of structured dictionaries

The downstream text splitter will consume these dictionaries.
"""

from typing import List, Dict, Any
from pathlib import Path

import pymupdf as fitz  # PyMuPDF library

def extract_text_from_pdf(pdf_path: str) -> List[Dict[str, Any]]:
    """
    Extract text from a single PDF file, page by page.

    Each returned dictionary represents one page and contains:
        - 'source_document': the PDF filename (e.g. "Pump_Manual.pdf")
        - 'page_number': 1-based page number (page 1, 2, 3, ...)
        - 'text': the extracted text of that page

    Args:
        pdf_path: Path to a single PDF file (absolute or relative).

    Returns:
        A list of dictionaries, one per page. If the file cannot be
        opened or read, an empty list is returned (and an error message
        is printed). This keeps the pipeline safe: one bad PDF will
        never crash the whole ingestion process.
    """
    source_name = Path(pdf_path).name  # keep only the filename, not the full path

    try:
        # Open the PDF in read-only mode using PyMuPDF
        document = fitz.open(pdf_path)
    except Exception as error:
        # Print a friendly message instead of crashing the application
        print(f"[WARNING] Could not open PDF '{source_name}': {error}")
        return []

    pages: List[Dict[str, Any]] = []

    try:
        # Loop over every page in the PDF
        for page_index in range(len(document)):
            page = document.load_page(page_index)

            # Extract the plain text of the page
            page_text = page.get_text("text")

            # Handle empty pages safely: keep them with an empty string
            # (they will simply be skipped later by the text splitter)
            if not page_text or page_text.strip() == "":
                page_text = ""

            pages.append(
                {
                    "source_document": source_name,
                    "page_number": page_index + 1,  # page numbers start at 1 for humans
                    "text": page_text,
                }
            )
    except Exception as error:
        # If something goes wrong while reading pages, report it
        print(f"[WARNING] Error reading pages of '{source_name}': {error}")
        return []

    finally:
        # Always close the PDF file to release memory and file handles
        document.close()

    return pages


def load_all_pdfs(folder_path: str) -> List[Dict[str, Any]]:
    """
    Read every PDF file inside a given folder and extract their text.

    This is the main entry point used by the backend. It walks the
    documents folder, skips non-PDF files, and safely handles:
        - missing folders
        - unreadable / corrupted PDFs
        - empty pages

    Args:
        folder_path: Path to the folder containing the PDF documents
                     (e.g. "backend/documents").

    Returns:
        A single flat list of page dictionaries (same structure as
        extract_text_from_pdf), containing the pages of ALL PDFs found.
    """
    folder = Path(folder_path)

    # 1. Check that the folder exists. If not, return an empty list.
    if not folder.exists():
        print(f"[WARNING] Documents folder not found: {folder_path}")
        return []

    if not folder.is_dir():
        print(f"[WARNING] Path is not a folder: {folder_path}")
        return []

    # 2. Find all .pdf files in the folder (case-insensitive check below)
    all_pages: List[Dict[str, Any]] = []

    for item in sorted(folder.iterdir()):
        # Skip folders and non-PDF files
        if not item.is_file():
            continue
        if item.suffix.lower() != ".pdf":
            continue

        # 3. Extract text from this PDF using the helper above
        print(f"[INFO] Loading PDF: {item.name}")
        pages = extract_text_from_pdf(str(item))
        all_pages.extend(pages)

        # Small summary per PDF for easier debugging
        total_chars = sum(len(page["text"]) for page in pages)
        print(f"       -> {len(pages)} page(s), {total_chars} character(s)")

    if not all_pages:
        print(f"[INFO] No PDF documents were found in: {folder_path}")

    return all_pages
