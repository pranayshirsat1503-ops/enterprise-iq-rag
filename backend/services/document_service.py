
import hashlib
import json
from pathlib import Path

from backend.services.document_loader import load_document
from backend.services.text_splitter import split_documents
from backend.services.vector_store import (
    create_vector_store,
    load_vector_store,
    save_vector_store
)

ROOT_DIR = Path(__file__).resolve().parents[2]
UPLOAD_DIR = ROOT_DIR / "data" / "uploads"
REGISTRY_PATH = ROOT_DIR / "data" / "document_registry.json"
VECTOR_INDEX_PATH = ROOT_DIR / "vector_db" / "index.faiss"


def calculate_file_hash(file_path: Path) -> str:
    """Calculate SHA-256 hash of a document."""
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def load_registry() -> dict:
    """Load the document registry."""
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not REGISTRY_PATH.exists():
        return {"documents": []}

    with open(REGISTRY_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def save_registry(registry: dict):
    """Save the document registry."""
    with open(REGISTRY_PATH, "w", encoding="utf-8") as file:
        json.dump(registry, file, indent=4)


def ingest_document(
    file_path: str,
    original_filename: str | None = None
):
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError("Document not found.")

    filename = original_filename or file_path.name

    # 1. Generate document fingerprint
    file_hash = calculate_file_hash(file_path)

    # 2. Check whether the document already exists
    registry = load_registry()

    for document in registry["documents"]:
        if document["file_hash"] == file_hash:
            return {
                "status": "duplicate",
                "filename": filename,
                "total_chunks": 0,
                "message": "This document has already been indexed."
            }

    # 3. Extract document content
    documents = load_document(str(file_path))

    for doc in documents:
        doc.metadata["source"] = filename
        doc.metadata["document_id"] = file_hash

    if not documents:
        raise ValueError("No readable text found in the document.")

    # 4. Split document into chunks
    chunks = split_documents(documents)

    if not chunks:
        raise ValueError("No text chunks generated.")

    # 5. Add chunks to FAISS
    if VECTOR_INDEX_PATH.exists():
        vector_store = load_vector_store()
        vector_store.add_documents(chunks)
    else:
        vector_store = create_vector_store(chunks)

    # 6. Save FAISS index
    save_vector_store(vector_store)

    # 7. Update registry only after successful indexing
    registry["documents"].append({
        "filename": filename,
        "stored_filename": file_path.name,
        "file_hash": file_hash,
        "total_sections": len(documents),
        "total_chunks": len(chunks)
    })
    save_registry(registry)

    return {
        "status": "success",
        "filename": filename,
        "total_sections": len(documents),
        "total_chunks": len(chunks),
        "message": "Document indexed successfully."
    }


def get_all_documents():
    """Return all documents stored in the document registry."""

    registry = load_registry()

    return {
        "total_documents": len(registry["documents"]),
        "documents": registry["documents"]
    }




def delete_document(document_id: str):
    """Delete a document and its associated FAISS vectors."""

    registry = load_registry()

    # 1. Find document in registry
    document = next(
        (
            doc for doc in registry["documents"]
            if doc["file_hash"] == document_id
        ),
        None
    )

    if document is None:
        raise ValueError("Document not found.")

    # 2. Locate physical uploaded file
    stored_filename = document.get("stored_filename")
    uploaded_file = None

    if stored_filename:
        uploaded_file = (UPLOAD_DIR / stored_filename).resolve()

        # Ensure the path remains inside uploads directory
        if uploaded_file.parent != UPLOAD_DIR.resolve():
            raise ValueError("Invalid stored file path.")

    # 3. Load FAISS vector store
    vector_store = load_vector_store()

    # 4. Find matching LangChain document IDs
    matching_ids = []

    for docstore_id in vector_store.index_to_docstore_id.values():
        stored_document = vector_store.docstore.search(docstore_id)

        if (
            not isinstance(stored_document, str)
            and stored_document.metadata.get("document_id") == document_id
        ):
            matching_ids.append(docstore_id)

    if not matching_ids:
        raise ValueError("No vectors found for this document.")

    # 5. Delete matching vectors
    vector_store.delete(ids=matching_ids)
    save_vector_store(vector_store)

    # 6. Remove document from registry
    registry["documents"] = [
        doc for doc in registry["documents"]
        if doc["file_hash"] != document_id
    ]

    save_registry(registry)

    # 7. Delete physical file if it exists
    if uploaded_file and uploaded_file.exists():
        uploaded_file.unlink()

    return {
        "status": "success",
        "filename": document["filename"],
        "deleted_chunks": len(matching_ids),
        "message": "Document and its vectors deleted successfully."
    }
