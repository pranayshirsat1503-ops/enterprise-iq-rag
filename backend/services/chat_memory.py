
from datetime import datetime, timezone

from sqlalchemy import select, desc
from langchain_core.messages import HumanMessage, AIMessage

from backend.database import SessionLocal
from backend.models import ChatSession, ChatMessage


MAX_HISTORY_MESSAGES = 10


def get_chat_history(session_id: str):
    """Retrieve the latest messages for a conversation."""

    with SessionLocal() as db:
        messages = db.scalars(
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.id.desc())
            .limit(MAX_HISTORY_MESSAGES)
        ).all()

        messages = list(reversed(messages))

        chat_history = []

        for message in messages:
            if message.role == "human":
                chat_history.append(HumanMessage(content=message.content))
            elif message.role == "ai":
                chat_history.append(AIMessage(content=message.content))

        return chat_history



def add_chat_message(session_id: str, question: str, answer: str):
    from datetime import datetime, timezone

    with SessionLocal() as db:
        try:
            session = db.get(ChatSession, session_id)

            if session is None:
                session = ChatSession(
                    id=session_id,
                    title=question.strip()[:60]
                )
                db.add(session)
                db.flush()

            elif not session.title:
                session.title = question.strip()[:60]

            db.add_all([
                ChatMessage(
                    session_id=session_id,
                    role="human",
                    content=question
                ),
                ChatMessage(
                    session_id=session_id,
                    role="ai",
                    content=answer
                )
            ])

            session.updated_at = datetime.now(timezone.utc)
            db.commit()

        except Exception:
            db.rollback()
            raise



def list_chat_sessions():
    """Retrieve all conversations, newest activity first."""

    with SessionLocal() as db:
        sessions = db.scalars(
            select(ChatSession).order_by(
                desc(ChatSession.updated_at)
            )
        ).all()

        return [
            {
                "session_id": session.id,
                "title": session.title,
                "created_at": session.created_at,
                "updated_at": session.updated_at
            }
            for session in sessions
        ]


def get_chat_session(session_id: str):
    """Retrieve a conversation and all its messages."""

    with SessionLocal() as db:
        session = db.get(ChatSession, session_id)

        if session is None:
            return None

        messages = db.scalars(
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.id.asc())
        ).all()

        return {
            "session_id": session.id,
            "title": session.title,
            "created_at": session.created_at,
            "updated_at": session.updated_at,
            "messages": [
                {
                    "id": message.id,
                    "role": message.role,
                    "content": message.content,
                    "created_at": message.created_at
                }
                for message in messages
            ]
        }


def clear_chat_history(session_id: str):
    """Delete a conversation and all its messages."""

    with SessionLocal() as db:
        try:
            session = db.get(ChatSession, session_id)

            if session is not None:
                db.delete(session)
                db.commit()

        except Exception:
            db.rollback()
            raise
