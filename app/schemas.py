from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    full_name: str | None = Field(default=None, max_length=120)


class UserLogin(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class UserUpdate(BaseModel):
    full_name: str | None = Field(default=None, max_length=120)


class UserOut(BaseModel):
    id: str
    email: EmailStr
    full_name: str | None = None
    created_at: datetime
    model_config = ConfigDict(from_attributes=True)


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class DocumentOut(BaseModel):
    id: str
    filename: str
    file_type: str = ".pdf"
    file_size_bytes: int = 0
    status: str
    page_count: int
    chunk_count: int = 0
    summary: str | None = None
    created_at: datetime
    model_config = ConfigDict(from_attributes=True)


class DocumentChunkOut(BaseModel):
    id: str
    page: int
    chunk_index: int
    section: str
    text: str


class DocumentChunksResponse(BaseModel):
    document_id: str
    filename: str
    total_chunks: int
    chunks: list[DocumentChunkOut]


class SourceOut(BaseModel):
    index: int = 1
    document_id: str
    filename: str
    page: int
    section: str = ""
    score: float = 0.0
    excerpt: str


class SummarizeRequest(BaseModel):
    style: Literal["executive", "bullet", "detailed"] = "executive"
    refresh: bool = False


class SummarizeResponse(BaseModel):
    document_id: str
    filename: str
    summary: str
    sources: list[SourceOut] = Field(default_factory=list)


class CompareRequest(BaseModel):
    document_ids: list[str] = Field(min_length=2, max_length=5)
    focus_topic: str | None = Field(default=None, max_length=500)


class CompareResponse(BaseModel):
    comparison: str
    documents: list[DocumentOut]
    sources: list[SourceOut]


class ChatCreate(BaseModel):
    title: str = Field(default="New chat", min_length=1, max_length=200)
    document_ids: list[str] = Field(default_factory=list)


class ChatUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    document_ids: list[str] | None = None


class ChatOut(BaseModel):
    id: str
    title: str
    document_ids: list[str] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime | None = None
    model_config = ConfigDict(from_attributes=True)


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=4000)
    document_ids: list[str] | None = None
    top_k: int | None = Field(default=None, ge=1, le=15)
    use_hybrid: bool = True


class AskResponse(BaseModel):
    message_id: str | None = None
    answer: str
    sources: list[SourceOut]


class MessageOut(BaseModel):
    id: str
    role: str
    content: str
    sources: list[SourceOut] = Field(default_factory=list)
    feedback: str | None = None
    model_name: str | None = None
    created_at: datetime
    model_config = ConfigDict(from_attributes=True)


class FeedbackRequest(BaseModel):
    feedback: Literal["up", "down"] | None = None
