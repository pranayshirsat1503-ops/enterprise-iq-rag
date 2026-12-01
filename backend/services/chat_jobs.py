
from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import select

from backend.database import SessionLocal
from backend.models import ChatJob
from backend.services.rag import answer_question
from backend.models import ChatJob, ChatSession


def create_chat_job(session_id: str, question: str) -> str:
    """Create a background job and ensure its chat session exists."""

    job_id = str(uuid4())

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

            job = ChatJob(
                id=job_id,
                session_id=session_id,
                question=question,
                status="pending"
            )

            db.add(job)
            db.commit()

            return job_id

        except Exception:
            db.rollback()
            raise


def process_chat_job(job_id: str):
    """Execute RAG processing independently of the frontend."""

    with SessionLocal() as db:
        job = db.get(ChatJob, job_id)

        if job is None:
            return

        job.status = "processing"
        db.commit()

        session_id = job.session_id
        question = job.question

    try:
        result = answer_question(
            question=question,
            session_id=session_id
        )

        with SessionLocal() as db:
            job = db.get(ChatJob, job_id)

            if job is None:
                return

            job.result = {
                "answer": result["answer"],
                "session_id": session_id,
                "retrieval_query": result["retrieval_query"],
                "sources": result.get("sources", []),
                "answerability": result.get("answerability")
            }

            job.status = "completed"
            job.completed_at = datetime.now(timezone.utc)
            db.commit()

    except Exception as error:
        print(f"Chat job {job_id} failed: {error}")

        with SessionLocal() as db:
            job = db.get(ChatJob, job_id)

            if job is not None:
                job.status = "failed"
                job.error = "Unable to process this question."
                job.completed_at = datetime.now(timezone.utc)
                db.commit()


def get_chat_job(job_id: str):
    """Retrieve the current job status and result."""

    with SessionLocal() as db:
        job = db.get(ChatJob, job_id)

        if job is None:
            return None

        return {
            "job_id": job.id,
            "session_id": job.session_id,
            "question": job.question,
            "status": job.status,
            "result": job.result,
            "error": job.error,
            "created_at": job.created_at,
            "completed_at": job.completed_at
        }


def list_chat_jobs(session_id: str):
    """List background jobs for a conversation."""

    with SessionLocal() as db:
        jobs = db.scalars(
            select(ChatJob)
            .where(ChatJob.session_id == session_id)
            .order_by(ChatJob.created_at.asc())
        ).all()

        return [
            {
                "job_id": job.id,
                "question": job.question,
                "status": job.status,
                "result": job.result,
                "error": job.error
            }
            for job in jobs
        ]
