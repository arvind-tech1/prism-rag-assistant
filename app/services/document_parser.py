from __future__ import annotations

import io
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
MAX_DOCX_XML_BYTES = 50 * 1024 * 1024  # Zip-bomb guard for extracted XML

_WORD_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_HEADING_MD_RE = re.compile(r"^(#{1,6})\s+(.+)$")


class DocumentValidationError(ValueError):
    """Raised when an uploaded file fails signature or format validation."""


def detect_extension(filename: str | None, content_type: str | None = None) -> str:
    """Resolve and validate supported document extension from filename or MIME type."""
    ext = Path(filename or "").suffix.lower()
    if ext in SUPPORTED_EXTENSIONS:
        return ext
    mime_map = {
        "application/pdf": ".pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
        "text/plain": ".txt",
        "text/markdown": ".md",
    }
    if content_type and content_type.split(";")[0].strip().lower() in mime_map:
        return mime_map[content_type.split(";")[0].strip().lower()]
    raise DocumentValidationError(
        "Unsupported file format. Supported formats: PDF, DOCX, TXT, MD."
    )


def validate_file_bytes(ext: str, content: bytes) -> None:
    """Verify file magic bytes / structure to reject spoofed or corrupt uploads."""
    if not content:
        raise DocumentValidationError("Uploaded file is empty.")

    if ext == ".pdf":
        if not content[:1024].lstrip().startswith(b"%PDF-"):
            raise DocumentValidationError("Invalid PDF signature.")
        return

    if ext == ".docx":
        if not content.startswith(b"PK\x03\x04"):
            raise DocumentValidationError("Invalid DOCX archive signature.")
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                if "word/document.xml" not in zf.namelist():
                    raise DocumentValidationError("DOCX archive is missing word/document.xml.")
                info = zf.getinfo("word/document.xml")
                if info.file_size > MAX_DOCX_XML_BYTES:
                    raise DocumentValidationError("DOCX document XML exceeds safety size limit.")
        except zipfile.BadZipFile as exc:
            raise DocumentValidationError("Corrupted DOCX archive.") from exc
        return

    if ext in {".txt", ".md"}:
        if b"\x00" in content[:4096]:
            raise DocumentValidationError("Binary content is not allowed in text files.")
        return

    raise DocumentValidationError("Unsupported file format.")


def _clean_text(text: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    cleaned = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _extract_pdf_pages(path: str) -> list[dict]:
    pages: list[dict] = []
    try:
        import pymupdf

        with pymupdf.open(path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                text = _clean_text(page.get_text("text"))
                if text:
                    pages.append({"page": page_number, "text": text, "section": f"Page {page_number}"})
        return pages
    except ImportError:
        from pypdf import PdfReader

        reader = PdfReader(path)
        for page_number, page in enumerate(reader.pages, start=1):
            text = _clean_text(page.extract_text() or "")
            if text:
                pages.append({"page": page_number, "text": text, "section": f"Page {page_number}"})
        return pages


def _extract_docx_pages(path: str) -> list[dict]:
    pages: list[dict] = []
    current_blocks: list[str] = []
    current_section = "Document"
    page_num = 1
    char_budget = 0
    virtual_page_chars = 2600

    with zipfile.ZipFile(path) as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    body = root.find("w:body", _WORD_NS)
    if body is None:
        return []

    def flush_page():
        nonlocal current_blocks, page_num, char_budget
        joined = "\n\n".join(b for b in current_blocks if b).strip()
        if joined:
            pages.append({"page": page_num, "text": joined, "section": current_section})
            page_num += 1
        current_blocks = []
        char_budget = 0

    for child in body:
        tag = child.tag.split("}")[-1]
        if tag == "p":
            has_page_break = any(
                br.attrib.get(f"{{{_WORD_NS['w']}}}type") == "page"
                for br in child.findall(".//w:br", _WORD_NS)
            )
            p_style = child.find("./w:pPr/w:pStyle", _WORD_NS)
            style_val = (
                p_style.attrib.get(f"{{{_WORD_NS['w']}}}val", "")
                if p_style is not None
                else ""
            )
            texts = [t.text for t in child.findall(".//w:t", _WORD_NS) if t.text]
            para_text = re.sub(r"\s+", " ", "".join(texts)).strip()
            if para_text:
                if style_val.lower().startswith("heading"):
                    current_section = para_text[:120]
                current_blocks.append(para_text)
                char_budget += len(para_text)
            if has_page_break or char_budget >= virtual_page_chars:
                flush_page()
        elif tag == "tbl":
            rows_text = []
            for row in child.findall(".//w:tr", _WORD_NS):
                cells = []
                for cell in row.findall("./w:tc", _WORD_NS):
                    cell_parts = [t.text for t in cell.findall(".//w:t", _WORD_NS) if t.text]
                    cell_str = re.sub(r"\s+", " ", "".join(cell_parts)).strip()
                    if cell_str:
                        cells.append(cell_str)
                if cells:
                    rows_text.append(" | ".join(cells))
            if rows_text:
                table_block = "\n".join(rows_text)
                current_blocks.append(table_block)
                char_budget += len(table_block)
                if char_budget >= virtual_page_chars:
                    flush_page()

    flush_page()
    return pages


def _decode_text_bytes(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _extract_text_pages(path: str) -> list[dict]:
    raw_text = _decode_text_bytes(Path(path).read_bytes())
    cleaned = _clean_text(raw_text)
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    pages: list[dict] = []
    current_blocks: list[str] = []
    current_section = "Section 1"
    page_num = 1
    char_budget = 0
    virtual_page_chars = 2600

    for para in paragraphs:
        heading_match = _HEADING_MD_RE.match(para.splitlines()[0])
        if heading_match and current_blocks and char_budget > 600:
            pages.append({
                "page": page_num,
                "text": "\n\n".join(current_blocks),
                "section": current_section,
            })
            page_num += 1
            current_blocks = []
            char_budget = 0
        if heading_match:
            current_section = heading_match.group(2).strip()[:120]

        current_blocks.append(para)
        char_budget += len(para)
        if char_budget >= virtual_page_chars:
            pages.append({
                "page": page_num,
                "text": "\n\n".join(current_blocks),
                "section": current_section,
            })
            page_num += 1
            current_blocks = []
            char_budget = 0

    if current_blocks:
        pages.append({
            "page": page_num,
            "text": "\n\n".join(current_blocks),
            "section": current_section,
        })
    return pages


def extract_document_pages(file_path: str, ext: str | None = None) -> list[dict]:
    """Extract normalized page/section records from PDF, DOCX, TXT, or MD files."""
    resolved_ext = (ext or Path(file_path).suffix).lower()
    if resolved_ext == ".pdf":
        return _extract_pdf_pages(file_path)
    if resolved_ext == ".docx":
        return _extract_docx_pages(file_path)
    if resolved_ext in {".txt", ".md"}:
        return _extract_text_pages(file_path)
    raise DocumentValidationError(f"Unsupported extension: {resolved_ext}")


def _split_long_segment(segment: str, chunk_size: int) -> list[str]:
    """Split an oversized segment on sentence or word boundaries."""
    if len(segment) <= chunk_size:
        return [segment]

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(segment) if s.strip()]
    if len(sentences) <= 1:
        sentences = segment.split(" ")

    parts: list[str] = []
    current = ""
    for token in sentences:
        if len(token) > chunk_size:
            if current:
                parts.append(current.strip())
                current = ""
            for i in range(0, len(token), chunk_size):
                parts.append(token[i : i + chunk_size])
            continue
        candidate = f"{current} {token}".strip() if current else token
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                parts.append(current.strip())
            current = token
    if current:
        parts.append(current.strip())
    return parts


def _build_overlap_prefix(previous_chunk: str, overlap: int) -> str:
    if overlap <= 0 or not previous_chunk:
        return ""
    tail = previous_chunk[-overlap:].strip()
    first_space = tail.find(" ")
    if first_space > 0 and len(tail) - first_space > 20:
        tail = tail[first_space + 1 :].strip()
    return tail


def chunk_pages(pages: list[dict], chunk_size: int, overlap: int) -> list[dict]:
    """Split extracted pages into semantically coherent overlapping chunks."""
    if chunk_size <= 0:
        raise ValueError("CHUNK_SIZE must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("CHUNK_OVERLAP must be non-negative and smaller than CHUNK_SIZE")

    chunks: list[dict] = []
    chunk_index = 0

    for page in pages:
        raw_text = (page.get("text") or "").strip()
        if not raw_text:
            continue

        paragraphs = [
            re.sub(r"[ \t]+", " ", p).strip()
            for p in re.split(r"\n{2,}", raw_text)
            if p.strip()
        ]
        segments: list[str] = []
        for para in paragraphs:
            segments.extend(_split_long_segment(para, chunk_size))

        current_parts: list[str] = []
        current_len = 0
        page_chunks: list[str] = []

        for seg in segments:
            sep_len = 2 if current_parts else 0
            if current_parts and current_len + sep_len + len(seg) > chunk_size:
                built = "\n\n".join(current_parts).strip()
                page_chunks.append(built)
                overlap_text = _build_overlap_prefix(built, overlap)
                if overlap_text and len(overlap_text) + 2 + len(seg) <= chunk_size:
                    current_parts = [overlap_text, seg]
                    current_len = len(overlap_text) + 2 + len(seg)
                else:
                    current_parts = [seg]
                    current_len = len(seg)
            else:
                current_parts.append(seg)
                current_len += sep_len + len(seg)

        if current_parts:
            page_chunks.append("\n\n".join(current_parts).strip())

        for text in page_chunks:
            if text:
                chunks.append(
                    {
                        "text": text,
                        "page": int(page["page"]),
                        "section": page.get("section") or f"Page {page['page']}",
                        "chunk_index": chunk_index,
                    }
                )
                chunk_index += 1

    return chunks
