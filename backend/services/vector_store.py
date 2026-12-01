
from pathlib import Path

from langchain_community.vectorstores import FAISS

from backend.services.embeddings import get_embeddings


ROOT_DIR = Path(__file__).resolve().parents[2]
VECTOR_DB_PATH = ROOT_DIR / "vector_db"


def create_vector_store(chunks):
    embeddings = get_embeddings()

    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    return vector_store


def save_vector_store(vector_store):
    VECTOR_DB_PATH.mkdir(parents=True, exist_ok=True)

    vector_store.save_local(str(VECTOR_DB_PATH))

    print("Vector database saved successfully!")


def load_vector_store():
    embeddings = get_embeddings()

    if not VECTOR_DB_PATH.exists():
        raise FileNotFoundError("Vector database not found.")

    vector_store = FAISS.load_local(
        str(VECTOR_DB_PATH),
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vector_store
