import os
import shutil
import tempfile
from pathlib import Path

_TEST_ROOT = Path(tempfile.mkdtemp(prefix="prism_rag_test_"))
os.environ["DATABASE_URL"] = f"sqlite:///{(_TEST_ROOT / 'test_rag.db').as_posix()}"
os.environ["CHROMA_PATH"] = str(_TEST_ROOT / "chroma")
os.environ["UPLOAD_DIR"] = str(_TEST_ROOT / "uploads")
os.environ["LLM_PROVIDER"] = "openai"
os.environ["EMBEDDING_PROVIDER"] = "local"
os.environ["OPENAI_API_KEY"] = "test-key"

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.db import Base, engine
from app.main import app

settings.DATABASE_URL = os.environ["DATABASE_URL"]
settings.CHROMA_PATH = os.environ["CHROMA_PATH"]
settings.UPLOAD_DIR = os.environ["UPLOAD_DIR"]
settings.LLM_PROVIDER = os.environ["LLM_PROVIDER"]
settings.EMBEDDING_PROVIDER = os.environ["EMBEDDING_PROVIDER"]
settings.OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]


@pytest.fixture()
def client():
    from app.services.vector_service import COLLECTION_NAME, get_collection

    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    col = get_collection()
    existing = col.get(include=[])
    if existing.get("ids"):
        col.delete(ids=existing["ids"])
    with TestClient(app) as test_client:
        yield test_client
    Base.metadata.drop_all(bind=engine)
    col = get_collection()
    existing = col.get(include=[])
    if existing.get("ids"):
        col.delete(ids=existing["ids"])


def register_and_login(client: TestClient, email: str, password: str = "StrongPass123", full_name: str | None = None) -> dict[str, str]:
    payload = {"email": email, "password": password}
    if full_name:
        payload["full_name"] = full_name
    reg = client.post("/api/v1/auth/register", json=payload)
    assert reg.status_code == 201
    login = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert login.status_code == 200
    token = login.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture()
def auth_headers(client: TestClient) -> dict[str, str]:
    return register_and_login(client, "alice@example.com", full_name="Alice")


@pytest.fixture()
def second_auth_headers(client: TestClient) -> dict[str, str]:
    return register_and_login(client, "bob@example.com", full_name="Bob")


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_TEST_ROOT, ignore_errors=True)
