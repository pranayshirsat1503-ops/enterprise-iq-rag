
from backend.services.vector_store import (
    load_vector_store,
    save_vector_store
)

print("Loading FAISS database...")

vector_store = load_vector_store()

# Identify vectors without document_id
orphaned_ids = []

for docstore_id, document in vector_store.docstore._dict.items():

    if not document.metadata.get("document_id"):
        orphaned_ids.append(docstore_id)

print("\nTotal vectors:", vector_store.index.ntotal)
print("Orphaned vectors:", len(orphaned_ids))
print(
    "Registered vectors:",
    vector_store.index.ntotal - len(orphaned_ids)
)

# Safety check before deletion
if not orphaned_ids:
    print("\nNo orphaned vectors found.")
    raise SystemExit

# Require explicit confirmation
confirmation = input(
    "\nType DELETE ORPHANED VECTORS to continue: "
)

if confirmation != "DELETE ORPHANED VECTORS":
    print("Cleanup cancelled.")
    raise SystemExit

# Remove only vectors without document_id
vector_store.delete(ids=orphaned_ids)

# Save updated database
save_vector_store(vector_store)

print("\nCleanup completed!")

print("Remaining FAISS vectors:", vector_store.index.ntotal)
print(
    "Remaining stored documents:",
    len(vector_store.docstore._dict)
)
