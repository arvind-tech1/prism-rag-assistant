from app.services.document_parser import chunk_pages, extract_document_pages


def extract_pages(pdf_path: str) -> list[dict]:
    """Return page-level text so every retrieved chunk can cite its PDF page."""
    return extract_document_pages(pdf_path, ext=".pdf")


__all__ = ["extract_pages", "chunk_pages"]
