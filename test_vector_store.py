from backend.services.document_loader import load_document
from backend.services.text_splitter import split_documents
from backend.services.vector_store import (
    create_vector_store,
    save_vector_store,
    load_vector_store
)

# Step 1: Load document
documents = load_document("data/uploads/sample.docx")

# Step 2: Split into chunks
chunks = split_documents(documents)

# Step 3: Create FAISS database
vector_store = create_vector_store(chunks)

print("Total chunks indexed:", len(chunks))

# Step 4: Save database
save_vector_store(vector_store)

# Step 5: Search the database
query = "How can I report a laptop issue?"

results = vector_store.similarity_search(query, k=2)

print("\nQuestion:", query)

for i, result in enumerate(results, start=1):
    print(f"\nResult {i}")
    print("Source:", result.metadata["source"])
    print("Content:", result.page_content)

# Step 6: Load saved database
loaded_store = load_vector_store()

print("\nSaved FAISS database loaded successfully!")

# Step 7: Search loaded database
loaded_results = loaded_store.similarity_search(query, k=2)

print("Search after loading:", len(loaded_results))
