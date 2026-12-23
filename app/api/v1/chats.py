from __future__ import annotations

import json
import logging

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db import SessionLocal, get_db
from app.dependencies import get_current_user
from app.models import ChatSession, Document, Message, User, utc_now
from app.schemas import (
    AskRequest,
    AskResponse,
    ChatCreate,
    ChatOut,
    ChatUpdate,
    FeedbackRequest,
    MessageOut,
)
from app.services.providers import (
    ProviderConfigurationError,
    ProviderExecutionError,
    ProviderUnavailableError,
)
from app.services.rag_service import (
    answer_question,
    get_active_model_name,
    stream_answer_question,
)
from app.services.vector_service import rehydrate_user_vectors

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/chats", tags=["chats"])


def _owned_chat(chat_id: str, user_id: str, db: Session) -> ChatSession:
    chat = db.scalar(
        select(ChatSession).where(ChatSession.id == chat_id, ChatSession.user_id == user_id)
    )
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    return chat


def _validate_user_document_ids(
    user_id: str, document_ids: list[str] | None, db: Session
) -> list[str]:
    if not document_ids:
        return []
    unique_ids = list(dict.fromkeys(document_ids))
    owned = set(
        db.scalars(
            select(Document.id).where(Document.user_id == user_id, Document.id.in_(unique_ids))
        )
    )
    if len(owned) != len(unique_ids):
        raise HTTPException(status_code=404, detail="One or more scoped documents were not found")
    return unique_ids


def _filename_map(user_id: str, db: Session) -> dict[str, str]:
    rows = db.execute(select(Document.id, Document.filename).where(Document.user_id == user_id)).all()
    return {doc_id: filename for doc_id, filename in rows}


def _chat_history(chat: ChatSession) -> list[dict[str, str]]:
    return [{"role": m.role, "content": m.content} for m in chat.messages]


def _resolve_scope(
    user_id: str,
    request_doc_ids: list[str] | None,
    chat_doc_ids: list[str] | None,
    db: Session,
) -> list[str] | None:
    if request_doc_ids is not None:
        return _validate_user_document_ids(user_id, request_doc_ids, db) or None
    if chat_doc_ids:
        return _validate_user_document_ids(user_id, chat_doc_ids, db) or None
    return None


@router.post("", response_model=ChatOut, status_code=201)
def create_chat(
    payload: ChatCreate,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    scoped_ids = _validate_user_document_ids(user.id, payload.document_ids, db)
    chat = ChatSession(
        user_id=user.id,
        title=payload.title.strip() or "New chat",
        document_ids=scoped_ids,
    )
    db.add(chat)
    db.commit()
    db.refresh(chat)
    return chat


@router.get("", response_model=list[ChatOut])
def list_chats(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    return list(
        db.scalars(
            select(ChatSession)
            .where(ChatSession.user_id == user.id)
            .order_by(ChatSession.created_at.desc())
        )
    )


@router.patch("/{chat_id}", response_model=ChatOut)
def update_chat(
    chat_id: str,
    payload: ChatUpdate,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    chat = _owned_chat(chat_id, user.id, db)
    if payload.title is not None:
        chat.title = payload.title.strip() or chat.title
    if payload.document_ids is not None:
        chat.document_ids = _validate_user_document_ids(user.id, payload.document_ids, db)
    chat.updated_at = utc_now()
    db.add(chat)
    db.commit()
    db.refresh(chat)
    return chat


@router.delete("/{chat_id}", status_code=204)
def delete_chat(
    chat_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    chat = _owned_chat(chat_id, user.id, db)
    db.delete(chat)
    db.commit()


@router.get("/{chat_id}/messages", response_model=list[MessageOut])
def get_messages(
    chat_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    chat = _owned_chat(chat_id, user.id, db)
    return list(chat.messages)


@router.post("/{chat_id}/ask", response_model=AskResponse)
def ask(
    chat_id: str,
    payload: AskRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    chat = _owned_chat(chat_id, user.id, db)
    scoped_ids = _resolve_scope(user.id, payload.document_ids, chat.document_ids, db)
    history = _chat_history(chat)
    names = _filename_map(user.id, db)
    rehydrate_user_vectors(db, user.id, scoped_ids)

    try:
        answer, sources = answer_question(
            user_id=user.id,
            question=payload.question,
            top_k=payload.top_k,
            chat_history=history,
            document_ids=scoped_ids,
            filename_map=names,
            use_hybrid=payload.use_hybrid,
        )
    except (ProviderConfigurationError, ProviderUnavailableError) as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ProviderExecutionError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    except Exception:
        logger.exception("Unexpected error during RAG ask")
        raise HTTPException(status_code=502, detail="The AI provider could not complete the request")

    user_msg = Message(session_id=chat.id, role="user", content=payload.question)
    assistant_msg = Message(
        session_id=chat.id,
        role="assistant",
        content=answer,
        sources=sources,
        model_name=get_active_model_name(),
    )
    chat.updated_at = utc_now()
    db.add(user_msg)
    db.add(assistant_msg)
    db.add(chat)
    db.commit()
    db.refresh(assistant_msg)
    return {"message_id": assistant_msg.id, "answer": answer, "sources": sources}


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/{chat_id}/ask/stream")
def ask_stream(
    chat_id: str,
    payload: AskRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    chat = _owned_chat(chat_id, user.id, db)
    scoped_ids = _resolve_scope(user.id, payload.document_ids, chat.document_ids, db)
    history = _chat_history(chat)
    names = _filename_map(user.id, db)
    rehydrate_user_vectors(db, user.id, scoped_ids)
    user_id = user.id
    session_id = chat.id
    question = payload.question

    def event_generator():
        try:
            final_answer = ""
            final_sources: list[dict] = []
            model_used = get_active_model_name()

            for item in stream_answer_question(
                user_id=user_id,
                question=question,
                top_k=payload.top_k,
                chat_history=history,
                document_ids=scoped_ids,
                filename_map=names,
                use_hybrid=payload.use_hybrid,
            ):
                etype = item["type"]
                if etype == "sources":
                    yield _sse("sources", {"sources": item["sources"]})
                elif etype == "token":
                    yield _sse("token", {"token": item["token"]})
                elif etype == "done":
                    final_answer = item["answer"]
                    final_sources = item["sources"]
                    model_used = item.get("model", model_used)

            with SessionLocal() as write_db:
                target_chat = write_db.get(ChatSession, session_id)
                if target_chat:
                    write_db.add(Message(session_id=session_id, role="user", content=question))
                    assistant_msg = Message(
                        session_id=session_id,
                        role="assistant",
                        content=final_answer,
                        sources=final_sources,
                        model_name=model_used,
                    )
                    target_chat.updated_at = utc_now()
                    write_db.add(assistant_msg)
                    write_db.add(target_chat)
                    write_db.commit()
                    write_db.refresh(assistant_msg)
                    message_id = assistant_msg.id
                else:
                    message_id = None

            yield _sse(
                "done",
                {
                    "message_id": message_id,
                    "answer": final_answer,
                    "sources": final_sources,
                },
            )
        except (ProviderConfigurationError, ProviderUnavailableError, ProviderExecutionError) as exc:
            yield _sse("error", {"detail": str(exc)})
        except Exception:
            logger.exception("Streaming ask failed")
            yield _sse("error", {"detail": "The AI provider could not complete the request"})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.patch("/{chat_id}/messages/{message_id}/feedback", response_model=MessageOut)
def set_message_feedback(
    chat_id: str,
    message_id: str,
    payload: FeedbackRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    chat = _owned_chat(chat_id, user.id, db)
    msg = db.scalar(
        select(Message).where(Message.id == message_id, Message.session_id == chat.id)
    )
    if not msg:
        raise HTTPException(status_code=404, detail="Message not found")
    msg.feedback = payload.feedback
    db.add(msg)
    db.commit()
    db.refresh(msg)
    return msg
