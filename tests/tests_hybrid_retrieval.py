import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

from backend.services.vector_store import load_vector_store
from backend.services.document_service import get_all_documents


def create_hybrid_retriever():
    vector_store = load_vector_store()

    # Retrieve all indexed document chunks
    all_docs = vector_store.similarity_search(
        "Generative AI",
        k=1000
    )

    # Build BM25 keyword retriever
    bm25_retriever = BM25Retriever.from_documents(all_docs)
    bm25_retriever.k = 5

    # Build FAISS semantic retriever
    faiss_retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}
    )

    # Combine BM25 and FAISS
    hybrid_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, faiss_retriever],
        weights=[0.5, 0.5]
    )

    return bm25_retriever, faiss_retriever, hybrid_retriever


def test_hybrid(question, retriever):
    print("\nQuestion:", question)

    results = retriever.invoke(question)

    for index, doc in enumerate(results, start=1):
        print(f"\nResult {index}")
        print("Source:", doc.metadata.get("source"))
        print("Page:", doc.metadata.get("page"))
        print("Content:", doc.page_content[:500])
        print("-" * 50)



if __name__ == "__main__":

    bm25, faiss, hybrid = create_hybrid_retriever()

    questions = [
        "What is Generative AI?",
        "What are the applications of GenAI?",
        "What are the phases of an LLM application lifecycle?"
    ]

    retrievers = {
        "BM25": bm25,
        "FAISS": faiss,
        "HYBRID": hybrid
    }

    for question in questions:

        print("\n" + "=" * 70)
        print("QUESTION:", question)
        print("=" * 70)

        for name, retriever in retrievers.items():

            print(f"\n--- {name} TOP 5 RESULTS ---")

            results = retriever.invoke(question)[:5]

            for rank, doc in enumerate(results, start=1):
                print(
                    f"Rank {rank} | "
                    f"Page {doc.metadata.get('page')}"
                )
                print(
                    "Content:",
                    doc.page_content[:150].replace("\n", " ")
                )
