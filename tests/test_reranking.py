
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from backend.services.vector_store import load_vector_store
from sentence_transformers import CrossEncoder

TOP_K = 5
FETCH_K = 20

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def retrieve_with_faiss(vector_store, question):
    return vector_store.similarity_search(
        question,
        k=TOP_K
    )


def retrieve_with_reranking(vector_store, reranker, question):
    # Step 1: Retrieve 20 candidates from FAISS.
    candidates = vector_store.similarity_search(
        question,
        k=FETCH_K
    )

    # Step 2: Create question-document pairs.
    pairs = [
        [question, doc.page_content]
        for doc in candidates
    ]

    # Step 3: Calculate relevance scores.
    scores = reranker.predict(pairs)

    # Step 4: Attach scores to documents.
    scored_documents = list(zip(scores, candidates))

    # Step 5: Sort by highest relevance score.
    scored_documents.sort(
        key=lambda item: item[0],
        reverse=True
    )

    # Step 6: Return the top 5 documents.
    return scored_documents[:TOP_K]


def display_results(method, results):
    print(f"\n--- {method} ---")

    for rank, item in enumerate(results, start=1):
        if method == "FAISS":
            doc = item
            score_text = ""
        else:
            score, doc = item
            score_text = f" | Reranker Score: {score:.4f}"

        print(
            f"Rank {rank} | "
            f"Page: {doc.metadata.get('page')}"
            f"{score_text}"
        )

        print(f"Content: {doc.page_content[:180]}...")


def main():
    print("Loading FAISS vector store...")
    vector_store = load_vector_store()

    print("Loading cross-encoder model...")
    reranker = CrossEncoder(RERANKER_MODEL)

    questions = [
        "What is Generative AI?",
        "What are the applications of GenAI?",
        "What are the phases of an LLM application lifecycle?"
    ]

    for question in questions:
        print("\n" + "=" * 70)
        print(f"QUESTION: {question}")
        print("=" * 70)

        # Baseline retrieval.
        faiss_results = retrieve_with_faiss(
            vector_store,
            question
        )

        display_results("FAISS", faiss_results)

        # Reranked retrieval.
        reranked_results = retrieve_with_reranking(
            vector_store,
            reranker,
            question
        )

        display_results("RERANKED FAISS", reranked_results)


if __name__ == "__main__":
    main()
