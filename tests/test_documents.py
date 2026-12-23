import io
import zipfile


def _pdf_bytes(text: str) -> bytes:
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


def _docx_bytes(text: str) -> bytes:
    buf = io.BytesIO()
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>"
    )
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", xml)
    return buf.getvalue()


def test_upload_list_chunks_and_delete_multi_format(client, auth_headers):
    txt_res = client.post(
        "/api/v1/documents/upload",
        headers=auth_headers,
        files={"file": ("policy.txt", b"Employees receive 20 days of annual leave.", "text/plain")},
    )
    assert txt_res.status_code == 201
    txt_doc = txt_res.json()
    assert txt_doc["file_type"] == ".txt"
    assert txt_doc["chunk_count"] >= 1

    docx_res = client.post(
        "/api/v1/documents/upload",
        headers=auth_headers,
        files={
            "file": (
                "spec.docx",
                _docx_bytes("Service SLA target is 99.95% monthly uptime."),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert docx_res.status_code == 201

    pdf_res = client.post(
        "/api/v1/documents/upload",
        headers=auth_headers,
        files={"file": ("guide.pdf", _pdf_bytes("Authentication uses HS256 JWT tokens."), "application/pdf")},
    )
    assert pdf_res.status_code == 201

    listed = client.get("/api/v1/documents", headers=auth_headers)
    assert listed.status_code == 200
    assert len(listed.json()) == 3

    filtered = client.get("/api/v1/documents?q=policy", headers=auth_headers)
    assert len(filtered.json()) == 1

    chunks = client.get(f"/api/v1/documents/{txt_doc['id']}/chunks", headers=auth_headers)
    assert chunks.status_code == 200
    assert chunks.json()["total_chunks"] >= 1
    assert "annual leave" in chunks.json()["chunks"][0]["text"]

    deleted = client.delete(f"/api/v1/documents/{txt_doc['id']}", headers=auth_headers)
    assert deleted.status_code == 204
    assert client.get(f"/api/v1/documents/{txt_doc['id']}", headers=auth_headers).status_code == 404


def test_upload_security_rejects_spoofed_and_invalid_files(client, auth_headers):
    bad_ext = client.post(
        "/api/v1/documents/upload",
        headers=auth_headers,
        files={"file": ("script.py", b"print('hi')", "text/x-python")},
    )
    assert bad_ext.status_code == 415

    spoofed_pdf = client.post(
        "/api/v1/documents/upload",
        headers=auth_headers,
        files={"file": ("fake.pdf", b"<html>not a pdf</html>", "application/pdf")},
    )
    assert spoofed_pdf.status_code == 422

    empty_file = client.post(
        "/api/v1/documents/upload",
        headers=auth_headers,
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert empty_file.status_code == 413


def test_document_user_isolation(client, auth_headers, second_auth_headers):
    res = client.post(
        "/api/v1/documents/upload",
        headers=auth_headers,
        files={"file": ("secret.txt", b"Confidential project codename Orion.", "text/plain")},
    )
    doc_id = res.json()["id"]

    assert len(client.get("/api/v1/documents", headers=second_auth_headers).json()) == 0
    assert client.get(f"/api/v1/documents/{doc_id}", headers=second_auth_headers).status_code == 404
    assert client.get(f"/api/v1/documents/{doc_id}/chunks", headers=second_auth_headers).status_code == 404
    assert client.delete(f"/api/v1/documents/{doc_id}", headers=second_auth_headers).status_code == 404
    assert client.post(f"/api/v1/documents/{doc_id}/summarize", headers=second_auth_headers).status_code == 404


def test_upload_rolls_back_vectors_when_db_commit_fails(client, auth_headers, monkeypatch):
    from sqlalchemy.orm import Session
    from app.services import vector_service

    original_commit = Session.commit
    calls = {"count": 0}

    def fail_once(self):
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("Simulated DB commit failure")
        return original_commit(self)

    before_count = vector_service.get_collection().count()
    monkeypatch.setattr(Session, "commit", fail_once)
    res = client.post(
        "/api/v1/documents/upload",
        headers=auth_headers,
        files={"file": ("rollback.txt", b"Rollback verification content.", "text/plain")},
    )
    assert res.status_code == 422
    assert vector_service.get_collection().count() == before_count


def test_chunks_and_vectors_rehydrate_after_chroma_wipe(client, auth_headers):
    res = client.post(
        "/api/v1/documents/upload",
        headers=auth_headers,
        files={"file": ("persist.txt", b"Persistent Neon chunks survive container restarts.", "text/plain")},
    )
    assert res.status_code == 201
    doc_id = res.json()["id"]

    # Simulate ephemeral container restart wiping ChromaDB while SQL/Postgres remains intact
    from app.services import vector_service

    col = vector_service.get_collection()
    existing = col.get(include=[])
    if existing.get("ids"):
        col.delete(ids=existing["ids"])
    assert vector_service.get_collection().count() == 0

    chunks_res = client.get(f"/api/v1/documents/{doc_id}/chunks", headers=auth_headers)
    assert chunks_res.status_code == 200
    assert chunks_res.json()["total_chunks"] == 1
    assert "Persistent Neon chunks" in chunks_res.json()["chunks"][0]["text"]
    assert vector_service.get_collection().count() == 1
