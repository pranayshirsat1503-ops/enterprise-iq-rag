
from backend.routes import chat as chat_route

from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Welcome to EnterpriseIQ API",
        "status": "running",
        "version": "1.0.0"
    }


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy"
    }


def test_openapi_documentation():
    response = client.get("/openapi.json")

    assert response.status_code == 200

    schema = response.json()

    assert schema["info"]["title"] == "EnterpriseIQ API"
    assert "/health" in schema["paths"]
    assert "/" in schema["paths"]

from pathlib import Path

from backend.routes import documents as documents_route
from backend.services import document_service


def test_document_upload_success(monkeypatch, tmp_path):
    registry = {"documents": []}

    # Isolate uploads inside pytest's temporary directory
    monkeypatch.setattr(documents_route, "UPLOAD_DIR", tmp_path)

    # Mock indexing without modifying the real FAISS database
    def mock_ingest_document(file_path, original_filename):
        stored_filename = Path(file_path).name

        registry["documents"].append({
            "stored_filename": stored_filename
        })

        return {
            "status": "indexed",
            "document_id": "test-document-001"
        }

    monkeypatch.setattr(
        documents_route, "ingest_document", mock_ingest_document
    )
    monkeypatch.setattr(
        document_service, "load_registry", lambda: registry
    )

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "sample.pdf",
                b"%PDF-1.4 test content",
                "application/pdf"
            )
        }
    )

    assert response.status_code == 200
    assert response.json()["status"] == "indexed"
    assert response.json()["document_id"] == "test-document-001"

    # Successfully indexed file should remain in temporary storage
    assert len(list(tmp_path.iterdir())) == 1


def test_document_upload_unsupported_extension(monkeypatch, tmp_path):
    monkeypatch.setattr(documents_route, "UPLOAD_DIR", tmp_path)

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "sample.txt",
                b"Unsupported document",
                "text/plain"
            )
        }
    )

    assert response.status_code == 400
    assert response.json()["detail"] == (
        "Only PDF and DOCX files are supported."
    )


def test_document_upload_duplicate(monkeypatch, tmp_path):
    monkeypatch.setattr(documents_route, "UPLOAD_DIR", tmp_path)

    monkeypatch.setattr(
        documents_route,
        "ingest_document",
        lambda file_path, original_filename: {
            "status": "duplicate",
            "document_id": "existing-document"
        }
    )

    monkeypatch.setattr(
        document_service,
        "load_registry",
        lambda: {"documents": []}
    )

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "duplicate.pdf",
                b"%PDF-1.4 duplicate test",
                "application/pdf"
            )
        }
    )

    assert response.status_code == 200
    assert response.json()["status"] == "duplicate"
    assert len(list(tmp_path.iterdir())) == 0


def test_list_documents(monkeypatch):
    expected_documents = {
        "documents": [
            {
                "document_id": "doc-001",
                "filename": "sample.pdf"
            }
        ]
    }

    monkeypatch.setattr(
        documents_route,
        "get_all_documents",
        lambda: expected_documents
    )

    response = client.get("/documents/")

    assert response.status_code == 200
    assert response.json() == expected_documents


def test_delete_document(monkeypatch):
    monkeypatch.setattr(
        documents_route,
        "delete_document",
        lambda document_id: {
            "message": "Document deleted successfully.",
            "document_id": document_id
        }
    )

    response = client.delete("/documents/doc-001")

    assert response.status_code == 200
    assert response.json()["document_id"] == "doc-001"


def test_chat_submit(monkeypatch):
    captured = {}

    def mock_create_chat_job(session_id, question):
        captured["session_id"] = session_id
        captured["question"] = question
        return "test-job-001"

    def mock_process_chat_job(job_id):
        captured["processed_job_id"] = job_id

    monkeypatch.setattr(
        chat_route, "create_chat_job", mock_create_chat_job
    )
    monkeypatch.setattr(
        chat_route, "process_chat_job", mock_process_chat_job
    )

    response = client.post(
        "/chat/submit",
        json={
            "question": "What is RAG?",
            "session_id": "test-session-001"
        }
    )

    assert response.status_code == 200
    assert response.json()["job_id"] == "test-job-001"
    assert response.json()["session_id"] == "test-session-001"
    assert response.json()["status"] == "pending"

    assert captured["question"] == "What is RAG?"
    assert captured["processed_job_id"] == "test-job-001"


def test_chat_submit_invalid_request():
    # Empty question should fail Pydantic validation
    response = client.post(
        "/chat/submit",
        json={
            "question": "",
            "session_id": "test-session-002"
        }
    )

    assert response.status_code == 422


def test_chat_job_status(monkeypatch):
    expected_job = {
        "job_id": "test-job-001",
        "session_id": "test-session-001",
        "question": "What is RAG?",
        "status": "completed",
        "result": {
            "answer": "RAG stands for Retrieval-Augmented Generation."
        },
        "error": None
    }

    monkeypatch.setattr(
        chat_route,
        "get_chat_job",
        lambda job_id: expected_job
    )

    response = client.get("/chat/jobs/test-job-001")

    assert response.status_code == 200
    assert response.json()["status"] == "completed"
    assert response.json()["result"]["answer"].startswith("RAG")


def test_chat_job_not_found(monkeypatch):
    monkeypatch.setattr(
        chat_route, "get_chat_job", lambda job_id: None
    )

    response = client.get("/chat/jobs/unknown-job")

    assert response.status_code == 404


def test_list_chat_sessions(monkeypatch):
    expected_sessions = [
        {
            "session_id": "test-session-001",
            "title": "What is RAG?"
        }
    ]

    monkeypatch.setattr(
        chat_route,
        "list_chat_sessions",
        lambda: expected_sessions
    )

    response = client.get("/chat/sessions")

    assert response.status_code == 200
    assert response.json() == expected_sessions


def test_get_chat_session(monkeypatch):
    expected_session = {
        "session_id": "test-session-001",
        "title": "What is RAG?",
        "messages": []
    }

    monkeypatch.setattr(
        chat_route,
        "get_chat_session",
        lambda session_id: expected_session
    )

    response = client.get("/chat/sessions/test-session-001")

    assert response.status_code == 200
    assert response.json() == expected_session


def test_get_chat_session_not_found(monkeypatch):
    monkeypatch.setattr(
        chat_route, "get_chat_session", lambda session_id: None
    )

    response = client.get("/chat/sessions/unknown-session")

    assert response.status_code == 404


def test_list_session_jobs(monkeypatch):
    expected_jobs = [
        {
            "job_id": "test-job-001",
            "question": "What is RAG?",
            "status": "completed",
            "result": None,
            "error": None
        }
    ]

    monkeypatch.setattr(
        chat_route,
        "list_chat_jobs",
        lambda session_id: expected_jobs
    )

    response = client.get(
        "/chat/sessions/test-session-001/jobs"
    )

    assert response.status_code == 200
    assert response.json() == expected_jobs


def test_clear_chat_session(monkeypatch):
    captured = {}

    def mock_clear_chat_history(session_id):
        captured["session_id"] = session_id

    monkeypatch.setattr(
        chat_route,
        "clear_chat_history",
        mock_clear_chat_history
    )

    response = client.delete("/chat/test-session-001")

    assert response.status_code == 200
    assert captured["session_id"] == "test-session-001"
