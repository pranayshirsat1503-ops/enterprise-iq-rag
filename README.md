# EnterpriseIQ – Enterprise AI Knowledge Assistant

EnterpriseIQ is a Retrieval-Augmented Generation (RAG) application that lets users upload enterprise documents and ask questions grounded in their contents. It combines document processing, semantic retrieval, LLM-based answer generation, citation validation, claim verification, chat history, and evaluation tooling.

> **Project status:** Portfolio prototype. It demonstrates an end-to-end RAG workflow, but it is not yet a hardened production deployment.

## Features

- Upload and process PDF and DOCX documents.
- Extract text, split it into chunks, generate embeddings, and index them in FAISS.
- Detect duplicate documents and support document deletion.
- Retrieve relevant passages using multi-query retrieval.
- Generate answers grounded in retrieved evidence.
- Validate source citations and verify answer claims.
- Abstain when the available documents do not sufficiently support an answer.
- Persist chat sessions and messages in PostgreSQL.
- Provide a FastAPI backend and Streamlit frontend.
- Run retrieval, answer-quality, citation, and abstention evaluations.

## Technology stack

- **Language:** Python
- **API:** FastAPI, Uvicorn
- **UI:** Streamlit
- **LLM:** Groq (`openai/gpt-oss-20b`)
- **RAG framework:** LangChain
- **Embeddings:** Sentence Transformers / Hugging Face
- **Vector store:** FAISS
- **Database:** PostgreSQL, SQLAlchemy, Psycopg
- **Testing:** Pytest

## Project structure

```text
EnterpriseIQ/
├── backend/
│   ├── main.py
│   ├── database.py
│   ├── models.py
│   ├── routes/
│   │   ├── chat.py
│   │   └── documents.py
│   └── services/
│       ├── llm.py
│       ├── document_loader.py
│       ├── text_splitter.py
│       ├── embeddings.py
│       ├── vector_store.py
│       ├── rag.py
│       ├── chat_memory.py
│       ├── document_service.py
│       └── chat_jobs.py
├── frontend/
│   └── app.py
├── data/
│   ├── uploads/                 # Local uploaded files (not committed)
│   └── document_registry.json   # Local document registry (not committed)
├── vector_db/                   # Local FAISS index (not committed)
├── evaluation/
│   ├── metrics.py
│   ├── retrieval_evaluator.py
│   ├── answer_evaluator.py
│   ├── citation_evaluator.py
│   ├── abstention_evaluator.py
│   ├── run_evaluation.py
│   └── reports/
├── scripts/
├── tests/
├── .env                         # Local secrets (not committed)
├── .gitignore
├── pytest.ini
└── requirements.txt
```

## Prerequisites

- Windows, macOS, or Linux
- Python 3.11 recommended
- PostgreSQL
- A Groq API key

## Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd EnterpriseIQ
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root. Use your own credentials; do not commit this file.

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b

DB_USER=postgres
DB_PASSWORD=your_postgresql_password
DB_HOST=localhost
DB_PORT=5432
DB_NAME=enterpriseiq_db
```

### 5. Create the PostgreSQL database

In PostgreSQL, create a database named `enterpriseiq_db` (or use the name configured in `.env`):

```sql
CREATE DATABASE enterpriseiq_db;
```

The application uses SQLAlchemy to connect to PostgreSQL. Ensure the database server is running before starting the backend.

## Run the application

Open two PowerShell terminals from the project root and activate the virtual environment in each.

### Terminal 1 – FastAPI backend

```powershell
uvicorn backend.main:app --reload
```

Open the API documentation at:

- http://127.0.0.1:8000/docs

### Terminal 2 – Streamlit frontend

```powershell
streamlit run frontend/app.py
```

Streamlit will print the local URL to open in your browser.

## RAG workflow

1. A user uploads a PDF or DOCX file.
2. The document loader extracts its text and metadata.
3. The text splitter creates smaller chunks.
4. The embedding model converts chunks into vectors.
5. FAISS stores the vectors for similarity-based retrieval.
6. The retriever searches for relevant evidence, including multiple query formulations.
7. The evidence sufficiency check determines whether the retrieved context can support an answer.
8. The LLM generates a response using the retrieved context.
9. Citation validation and claim verification check the generated response against its sources.
10. The chat interaction is persisted in PostgreSQL.

When the documents do not contain sufficient evidence, the system is designed to abstain rather than invent an answer.

## Evaluation

Run the test suite:

```powershell
pytest tests/ -v
```

Run the non-integration tests separately:

```powershell
pytest tests/ -m "not integration" -v
```

Run the evaluation framework:

```powershell
python -m evaluation.run_evaluation
```

Evaluation scripts and reports are maintained under `evaluation/`. Integration tests may call external LLM services and can be affected by API rate limits or quota.

## Current limitations and future improvements

This is a portfolio prototype, not a security-hardened enterprise deployment. Important next steps include:

- Add authentication, authorization, and user-level document/session isolation.
- Replace in-process background jobs with a durable queue such as Celery, RQ, or an equivalent worker system.
- Add structured logging, tracing, monitoring, and operational metrics.
- Add upload malware scanning and stricter content/security controls.
- Add Docker-based deployment and CI workflows.
- Review and pin a minimal set of direct dependencies for reproducible installation.
- Expand evaluation datasets and test rate-limit handling.

## Security

- Keep `.env` and all API/database credentials private.
- Do not commit uploaded business documents, local FAISS indexes, or evaluation data containing confidential information.
- Rotate any credential that is accidentally exposed.

## License

Add a license before distributing or reusing this project publicly.
