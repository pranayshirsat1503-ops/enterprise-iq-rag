
from collections import Counter
from pathlib import Path

from backend.services.vector_store import load_vector_store

vector_store = load_vector_store()

source_counts = Counter()
document_counts = Counter()
missing_metadata = 0

for stored_document in vector_store.docstore._dict.values():

    source = stored_document.metadata.get("source", "Unknown")
    document_id = stored_document.metadata.get("document_id")

    source_counts[source] += 1

    if document_id:
        document_counts[document_id] += 1
    else:
        missing_metadata += 1

print("\n========== FAISS INSPECTION ==========")

print("\nTotal vectors:", vector_store.index.ntotal)

print("\nVectors grouped by source:")

for source, count in source_counts.items():
    print(f"{source}: {count}")

print("\nVectors grouped by document ID:")

for document_id, count in document_counts.items():
    print(f"{document_id}: {count}")

print("\nVectors without document ID:", missing_metadata)

print("\n=====================================")
