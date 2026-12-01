import logging

logger = logging.getLogger(__name__)
from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field

from backend.services.chat_memory import (
    clear_chat_history,
    list_chat_sessions,
    get_chat_session,
)

from backend.services.chat_jobs import (
    create_chat_job,
    process_chat_job,
    get_chat_job,
    list_chat_jobs,
)


router = APIRouter(
    prefix="/chat",
    tags=["Chat"]
)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(min_length=1, max_length=36)


@router.post("/submit")
def submit_chat(
    request: ChatRequest,
    background_tasks: BackgroundTasks
):
    try:
        job_id = create_chat_job(
            session_id=request.session_id,
            question=request.question
        )

        background_tasks.add_task(
            process_chat_job,
            job_id
        )

        return {
            "job_id": job_id,
            "session_id": request.session_id,
            "status": "pending",
            "message": "Your question has been submitted."
        }

    except Exception as error:
        logger.exception("Unable to submit chat job")

        raise HTTPException(
            status_code=500,
            detail="Unable to submit your question."
        )


@router.get("/jobs/{job_id}")
def chat_job_status(job_id: str):
    try:
        job = get_chat_job(job_id)

        if job is None:
            raise HTTPException(
                status_code=404,
                detail="Chat job not found."
            )

        return job

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve chat job status."
        )


@router.get("/sessions/{session_id}/jobs")
def session_jobs(session_id: str):
    try:
        return list_chat_jobs(session_id)

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve conversation jobs."
        )


@router.get("/sessions")
def get_sessions():
    try:
        return list_chat_sessions()

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve conversation sessions."
        )


@router.get("/sessions/{session_id}")
def get_session(session_id: str):
    try:
        session = get_chat_session(session_id)

        if session is None:
            raise HTTPException(
                status_code=404,
                detail="Conversation not found."
            )

        return session

    except HTTPException:
        raise

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve conversation."
        )


@router.delete("/{session_id}")
def clear_session(session_id: str):
    try:
        clear_chat_history(session_id)

        return {
            "message": "Conversation history cleared successfully",
            "session_id": session_id
        }

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Unable to clear conversation history."
        )
