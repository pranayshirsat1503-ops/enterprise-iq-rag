
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from backend.services.vector_store import load_vector_store

TOP_K = 5
FETCH_K = 20
LAMBDA_VALUES = [0.3, 0.5, 0.7]


def retrieve_with_similarity(vector_store, question):
    return vector_store.similarity_search(
        question,
        k=TOP_K
    )


def compare_mmr_settings(vector_store, question):
    for lambda_value in LAMBDA_VALUES:

        results = vector_store.max_marginal_relevance_search(
            question,
            k=TOP_K,
            fetch_k=FETCH_K,
            lambda_mult=lambda_value
        )

        print(f"\n--- MMR LAMBDA: {lambda_value} ---")

        for rank, doc in enumerate(results, start=1):
            print(
                f"Rank {rank} | "
                f"Page {doc.metadata.get('page')} | "
                f"Content: {doc.page_content[:150]}..."
            )


def display_results(method, results):
    print(f"\n--- {method} TOP {TOP_K} ---")

    for rank, doc in enumerate(results, start=1):
        print(
            f"Rank {rank} | "
            f"Page {doc.metadata.get('page')} | "
            f"Source: {doc.metadata.get('source')}"
        )

        print(f"Content: {doc.page_content[:180]}...")


def main():
    vector_store = load_vector_store()

    questions = [
        "What is Generative AI?",
        "What are the applications of GenAI?",
        "What are the phases of an LLM application lifecycle?"
    ]

    for question in questions:
        print("\n" + "=" * 70)
        print(f"QUESTION: {question}")
        print("=" * 70)

        similarity_results = retrieve_with_similarity(
            vector_store,
            question
        )

        display_results(
            "FAISS SIMILARITY",
            similarity_results
        )

        compare_mmr_settings(vector_store, question)


if __name__ == "__main__":
    main()
