"""PDF extraction and page-aware chunking for the RAG lab."""
from __future__ import annotations

import io

WINDOW = 160   # words per passage
OVERLAP = 32   # words repeated from the preceding window on the same page


def chunks(text: str, size: int = WINDOW, overlap: int = OVERLAP) -> list[str]:
    """Split one page of text into overlapping word windows.

    Windows never cross a page boundary. The step is size - overlap, and
    the last window stops as soon as it reaches the end of the page.
    A 300-word page gives windows of 160, 160 and 44 words.
    """
    words = text.split()
    if not words:
        return []
    step = size - overlap
    out: list[str] = []
    for start in range(0, len(words), step):
        out.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return out


def extract_rows(data: bytes, filename: str, max_pages: int = 500):
    """Return a list of (filename, physical_page, passage) tuples.

    Pages are numbered from 1 in physical PDF order (not printed numbers).
    """
    from pypdf import PdfReader  # imported lazily so chunks() works without it

    reader = PdfReader(io.BytesIO(data))
    if len(reader.pages) > max_pages:
        raise ValueError(f"PDF has {len(reader.pages)} pages; the limit is {max_pages}.")
    rows = []
    for page_number, page in enumerate(reader.pages, 1):
        for passage in chunks(page.extract_text() or ""):
            rows.append((filename, page_number, passage))
    return rows


if __name__ == "__main__":
    print([len(c.split()) for c in chunks("x " * 300)])
