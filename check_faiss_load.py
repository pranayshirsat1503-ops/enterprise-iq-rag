
from pathlib import Path
from langchain_community.vectorstores import FAISS
from backend.services.embeddings import get_embeddings

ROOT_DIR = Path(__file__).resolve().parent
VECTOR_DB_PATH = ROOT_DIR / "vector_db"

print("Testing FAISS database loading...")

try:
    embeddings = get_embeddings()

    vector_store = FAISS.load_local(
        str(VECTOR_DB_PATH),
        embeddings,
        allow_dangerous_deserialization=True
    )

    print("\nFAISS loaded successfully!")

    print(
        "Total vectors:",
        vector_store.index.ntotal
    )

    print(
        "Stored documents:",
        len(vector_store.docstore._dict)
    )

    print("\nFAISS database is readable.")

except Exception as e:

    print("\nFAISS LOAD FAILED")
    print("Error type:", type(e).__name__)
    print("Error:", str(e))
