import io
import zipfile
import pytest

from app.services.document_parser import (
    DocumentValidationError,
    chunk_pages,
    detect_extension,
    extract_document_pages,
    validate_file_bytes,
)
from app.services.pdf_service import chunk_pages as pdf_chunk_pages


def _make_sample_docx_bytes(text: str) -> bytes:
    buf = io.BytesIO()
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body>"
        '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Architecture Overview</w:t></w:r></w:p>'
        f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>"
        "</w:body></w:document>"
    )
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", xml)
    return buf.getvalue()


def _make_sample_pdf_bytes(text: str) -> bytes:
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1") + stream + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return bytes(out)


def test_chunk_pages_preserves_page_metadata():
    chunks = pdf_chunk_pages([{"page": 3, "text": "Sentence one. " * 20}], chunk_size=80, overlap=15)
    assert len(chunks) > 1
    assert all(item["page"] == 3 for item in chunks)
    assert all(item["text"] for item in chunks)


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        chunk_pages([{"page": 1, "text": "hello"}], chunk_size=10, overlap=10)


def test_extract_pdf_docx_and_markdown(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    pdf_bytes = _make_sample_pdf_bytes("Vector search improves document retrieval.")
    validate_file_bytes(".pdf", pdf_bytes)
    pdf_path.write_bytes(pdf_bytes)
    pdf_pages = extract_document_pages(str(pdf_path), ext=".pdf")
    assert len(pdf_pages) == 1
    assert "Vector search" in pdf_pages[0]["text"]

    docx_path = tmp_path / "sample.docx"
    docx_bytes = _make_sample_docx_bytes("Hybrid retrieval fuses BM25 and dense vectors.")
    validate_file_bytes(".docx", docx_bytes)
    docx_path.write_bytes(docx_bytes)
    docx_pages = extract_document_pages(str(docx_path), ext=".docx")
    assert len(docx_pages) == 1
    assert docx_pages[0]["section"] == "Architecture Overview"
    assert "Hybrid retrieval" in docx_pages[0]["text"]

    md_path = tmp_path / "notes.md"
    md_path.write_text("# Release Notes\n\nAdded streaming responses and citations.", encoding="utf-8")
    md_pages = extract_document_pages(str(md_path), ext=".md")
    assert md_pages[0]["section"] == "Release Notes"


def test_file_signature_validation_blocks_spoofed_uploads():
    with pytest.raises(DocumentValidationError):
        detect_extension("malware.exe", "application/octet-stream")
    with pytest.raises(DocumentValidationError):
        validate_file_bytes(".pdf", b"Not actually a PDF file")
    with pytest.raises(DocumentValidationError):
        validate_file_bytes(".docx", b"PK\x03\x04invalid-zip-content")
    with pytest.raises(DocumentValidationError):
        validate_file_bytes(".txt", b"binary\x00data")
