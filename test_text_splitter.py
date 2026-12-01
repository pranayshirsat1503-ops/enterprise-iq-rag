from backend.services.document_loader import load_document
from backend.services.text_splitter import split_documents

file_path = "data/uploads/sample.docx"

# Step 1: Load document
documents = load_document(file_path)

# Step 2: Split into chunks
chunks = split_documents(
    documents,
    chunk_size=500,
    chunk_overlap=100
)

print("Total documents:", len(documents))
print("Total chunks:", len(chunks))

# Step 3: Inspect chunks
for i, chunk in enumerate(chunks, start=1):
    print("\n-----------------------------")
    print("Chunk:", i)
    print("Metadata:", chunk.metadata)
    print("Content:", chunk.page_content)