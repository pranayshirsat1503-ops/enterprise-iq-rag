from backend.services.document_loader import load_document
from backend.services.text_splitter import split_documents
from backend.services.embeddings import get_embeddings

# Step 1: Load document
documents = load_document("data/uploads/sample.docx")

# Step 2: Create chunks
chunks = split_documents(documents)

# Step 3: Load embedding model
embeddings = get_embeddings()

# Step 4: Convert chunks into vectors
vectors = embeddings.embed_documents(
    [chunk.page_content for chunk in chunks]
)

print("Total chunks:", len(chunks))
print("Total vectors:", len(vectors))
print("Vector dimensions:", len(vectors[0]))
print("\nFirst vector:")
print(vectors[0][:10])



import numpy as np

query = "How can I report a laptop issue?"

# Convert question into an embedding
query_vector = embeddings.embed_query(query)

# Calculate cosine similarity
similarities = [
    np.dot(query_vector, vector)
    for vector in vectors
]

# Find the most relevant chunk
best_index = int(np.argmax(similarities))

print("\nUser Question:", query)
print("Best Matching Chunk:", best_index + 1)
print("Similarity Score:", round(float(similarities[best_index]), 4))
print("\nRetrieved Content:")
print(chunks[best_index].page_content)
