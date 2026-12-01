
from pathlib import Path
from datetime import datetime
import json
import shutil
import sys

# Project root
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from langchain_community.vectorstores import FAISS
from backend.services.document_loader import load_document
from backend.services.text_splitter import split_documents
from backend.services.embeddings import get_embeddings


REGISTRY_PATH = ROOT_DIR / "data" / "document_registry.json"
UPLOAD_DIR = ROOT_DIR / "data" / "uploads"
VECTOR_DB_PATH = ROOT_DIR / "vector_db"


def rebuild_vector_index():

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    temp_path = ROOT_DIR / f"vector_db_rebuild_{timestamp}"
    rollback_path = ROOT_DIR / f"vector_db_pre_rebuild_{timestamp}"

    # 1. Read document registry
    with open(REGISTRY_PATH, "r", encoding="utf-8") as file:
        registry = json.load(file)

    registered_documents = registry.get("documents", [])

    if not registered_documents:
        raise RuntimeError("No registered documents found.")

    all_chunks = []
    expected_chunks = 0

    print("\n========== DOCUMENT REPROCESSING ==========")

    # 2. Reload and split every registered document
    for item in registered_documents:

        filename = item["filename"]
        stored_filename = item["stored_filename"]
        document_id = item["file_hash"]

        file_path = UPLOAD_DIR / stored_filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Uploaded document missing: {file_path}"
            )

        expected_chunks += int(item.get("total_chunks", 0))

        print(f"\nProcessing: {filename}")

        documents = load_document(str(file_path))

        if not documents:
            raise RuntimeError(
                f"No text extracted from {filename}"
            )

        # Restore original metadata
        for document in documents:
            document.metadata["source"] = filename
            document.metadata["document_id"] = document_id

        chunks = split_documents(documents)

        if not chunks:
            raise RuntimeError(
                f"No chunks generated for {filename}"
            )

        all_chunks.extend(chunks)

        print("Extracted sections:", len(documents))
        print("Generated chunks:", len(chunks))

    # 3. Validate total chunk count
    actual_chunks = len(all_chunks)

    print("\n========== CHUNK VALIDATION ==========")
    print("Expected chunks:", expected_chunks)
    print("Generated chunks:", actual_chunks)

    if actual_chunks != expected_chunks:
        raise RuntimeError(
            "Chunk count mismatch. Existing index will not be replaced."
        )

    # 4. Validate chunk metadata
    missing_indexes = [
        chunk for chunk in all_chunks
        if chunk.metadata.get("chunk_index") is None
    ]

    if missing_indexes:
        raise RuntimeError(
            f"{len(missing_indexes)} chunks have missing chunk indexes."
        )

    # 5. Build a new temporary FAISS index
    print("\n========== BUILDING FAISS INDEX ==========")

    embeddings = get_embeddings()

    vector_store = FAISS.from_documents(
        documents=all_chunks,
        embedding=embeddings,
    )

    temp_path.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(temp_path))

    # 6. Reload and verify the temporary index
    print("\n========== VERIFYING NEW INDEX ==========")

    verified_store = FAISS.load_local(
        str(temp_path),
        embeddings,
        allow_dangerous_deserialization=True,
    )

    indexed_documents = list(
        verified_store.docstore._dict.values()
    )

    verified_count = len(indexed_documents)

    if verified_count != actual_chunks:
        raise RuntimeError(
            f"Index verification failed: "
            f"expected {actual_chunks}, found {verified_count}"
        )

    verified_missing_indexes = sum(
        1 for doc in indexed_documents
        if doc.metadata.get("chunk_index") is None
    )

    if verified_missing_indexes:
        raise RuntimeError(
            "Verified index contains chunks without chunk indexes."
        )

    print("Verified indexed chunks:", verified_count)
    print("Missing chunk indexes:", verified_missing_indexes)

    # 7. Replace the existing index only after successful verification
    print("\n========== REPLACING INDEX ==========")

    if VECTOR_DB_PATH.exists():
        shutil.move(str(VECTOR_DB_PATH), str(rollback_path))

    try:
        shutil.move(str(temp_path), str(VECTOR_DB_PATH))

    except Exception:
        # Restore the original index if replacement fails
        if rollback_path.exists() and not VECTOR_DB_PATH.exists():
            shutil.move(str(rollback_path), str(VECTOR_DB_PATH))
        raise

    print("\n========== REBUILD SUCCESSFUL ==========")
    print("Total indexed chunks:", verified_count)
    print("New index:", VECTOR_DB_PATH)

    if rollback_path.exists():
        print("Previous index preserved at:", rollback_path)


if __name__ == "__main__":
    rebuild_vector_index()
