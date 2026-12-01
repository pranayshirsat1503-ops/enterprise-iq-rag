
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.services import chat_jobs
from backend.services.chat_jobs import (
    create_chat_job,
    process_chat_job,
    get_chat_job,
)
from backend.services.chat_memory import (
    get_chat_history,
    clear_chat_history,
    add_chat_message,
)


client = TestClient(app)


@pytest.mark.integration
def test_complete_background_chat_workflow():
    """
    Test the complete workflow:

    API submission -> PostgreSQL job -> RAG -> Groq
    -> PostgreSQL result -> API retrieval.
    """

    session_id = str(uuid.uuid4())

    question = (
        "What is the annual leave entitlement, "
        "and how many days can employees carry forward?"
    )

    try:
        # 1. Submit question through FastAPI
        submit_response = client.post(
            "/chat/submit",
            json={
                "question": question,
                "session_id": session_id,
            },
        )

        assert submit_response.status_code == 200

        submission = submit_response.json()
        job_id = submission["job_id"]

        assert submission["session_id"] == session_id
        assert submission["status"] == "pending"

        print("\nSubmitted job:", job_id)

        # 2. Retrieve completed job
        status_response = client.get(
            f"/chat/jobs/{job_id}"
        )

        assert status_response.status_code == 200

        job = status_response.json()

        assert job["status"] == "completed", (
            f"Job failed: {job.get('error')}"
        )

        # 3. Validate generated result
        result = job["result"]

        assert result is not None
        assert result["session_id"] == session_id

        answer = result["answer"]
        sources = result["sources"]

        assert isinstance(answer, str)
        assert answer.strip() != ""

        assert "18" in answer
        assert "5" in answer

        assert isinstance(sources, list)

        assert any(
            "EnterpriseIQ_Sample_HR_Leave_Policy.pdf"
            in source.get("source", "")
            for source in sources
        )

        print("\nGenerated answer:", answer)
        print("Number of sources:", len(sources))

        # 4. Verify PostgreSQL conversation persistence
        history = get_chat_history(session_id)

        assert len(history) == 2
        assert history[0].content == question
        assert history[1].content == answer

        print("\nPostgreSQL persistence verified.")

    finally:
        clear_chat_history(session_id)

    # 5. Verify cleanup
    assert get_chat_history(session_id) == []

    print("\nBackground chat integration test passed!")


@pytest.mark.integration
def test_background_job_failure_handling(monkeypatch):
    """
    Verify that a failed RAG operation updates the job status
    and stores a safe error message in PostgreSQL.
    """

    session_id = str(uuid.uuid4())
    question = "Simulate a failed AI request."

    try:
        # 1. Create a real PostgreSQL job
        job_id = create_chat_job(
            session_id=session_id,
            question=question,
        )

        assert job_id is not None

        # 2. Simulate Groq/RAG failure
        def mock_answer_question(question, session_id):
            raise RuntimeError(
                "Simulated Groq API failure"
            )

        monkeypatch.setattr(
            chat_jobs,
            "answer_question",
            mock_answer_question,
        )

        # 3. Execute actual background processor
        process_chat_job(job_id)

        # 4. Retrieve updated job
        job = get_chat_job(job_id)

        assert job is not None
        assert job["status"] == "failed"

        assert job["error"] == (
            "Unable to process this question."
        )

        assert job["completed_at"] is not None

        # 5. Verify internal exception is not exposed
        assert (
            "Simulated Groq API failure"
            not in job["error"]
        )

        # 6. Verify API returns failed status
        response = client.get(
            f"/chat/jobs/{job_id}"
        )

        assert response.status_code == 200
        assert response.json()["status"] == "failed"

        print("\nBackground failure handling verified!")

    finally:
        clear_chat_history(session_id)


@pytest.mark.integration
def test_concurrent_chat_sessions(monkeypatch):
    """
    Verify that concurrent jobs maintain separate chat sessions
    and do not mix conversation messages.
    """

    session_a = str(uuid.uuid4())
    session_b = str(uuid.uuid4())

    question_a = "What is RAG?"
    question_b = "What is vector search?"

    answer_a = f"Mock answer for {session_a}"
    answer_b = f"Mock answer for {session_b}"

    try:
        # 1. Create independent PostgreSQL jobs
        job_a = create_chat_job(
            session_a,
            question_a,
        )

        job_b = create_chat_job(
            session_b,
            question_b,
        )

        # 2. Mock RAG responses.
        # Important: The real answer_question() function
        # also saves the conversation to PostgreSQL.
        # Our mock must reproduce that side effect.

        def mock_answer_question(question, session_id):
            answer = f"Mock answer for {session_id}"

            add_chat_message(
                session_id,
                question,
                answer,
            )

            return {
                "answer": answer,
                "retrieval_query": question,
                "sources": [],
                "answerability": "SUFFICIENT",
            }

        monkeypatch.setattr(
            chat_jobs,
            "answer_question",
            mock_answer_question,
        )

        # 3. Process both jobs concurrently
        with ThreadPoolExecutor(max_workers=2) as executor:

            future_a = executor.submit(
                process_chat_job,
                job_a,
            )

            future_b = executor.submit(
                process_chat_job,
                job_b,
            )

            future_a.result()
            future_b.result()

        # 4. Retrieve both jobs
        result_a = get_chat_job(job_a)
        result_b = get_chat_job(job_b)

        assert result_a is not None
        assert result_b is not None

        assert result_a["status"] == "completed"
        assert result_b["status"] == "completed"

        # 5. Verify session ownership
        assert result_a["result"]["session_id"] == session_a
        assert result_b["result"]["session_id"] == session_b

        # 6. Verify answers are not mixed
        assert result_a["result"]["answer"] == answer_a
        assert result_b["result"]["answer"] == answer_b

        # 7. Verify PostgreSQL conversation isolation
        history_a = get_chat_history(session_a)
        history_b = get_chat_history(session_b)

        assert len(history_a) == 2
        assert len(history_b) == 2

        assert history_a[0].content == question_a
        assert history_a[1].content == answer_a

        assert history_b[0].content == question_b
        assert history_b[1].content == answer_b

        assert session_b not in history_a[1].content
        assert session_a not in history_b[1].content

        print("\nConcurrent session isolation verified!")
        print("Session A:", session_a)
        print("Session B:", session_b)

    finally:
        # 8. Clean up both test sessions
        clear_chat_history(session_a)
        clear_chat_history(session_b)
