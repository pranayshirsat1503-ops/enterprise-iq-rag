
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from backend.services.vector_store import load_vector_store

DATASET_PATH = ROOT_DIR / "tests" / "evaluation_dataset.json"

TOP_K = 5
FETCH_K = 20
LAMBDA_VALUES = [0.3, 0.5, 0.7]


def calculate_metrics(results, relevant_source, relevant_pages):
    # Evaluate exactly the top 5 chunks.
    results = results[:TOP_K]

    relevant_count = sum(
        1 for doc in results
        if (
            doc.metadata.get("source") == relevant_source
            and doc.metadata.get("page") in relevant_pages
        )
    )

    precision = relevant_count / TOP_K
    hit_rate = int(relevant_count > 0)

    return precision, hit_rate


def evaluate():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    vector_store = load_vector_store()

    methods = {
        "FAISS": lambda question: vector_store.similarity_search(
            question,
            k=TOP_K
        )
    }

    # Add three MMR configurations.
    for lambda_value in LAMBDA_VALUES:
        methods[f"MMR_{lambda_value}"] = (
            lambda question, value=lambda_value:
            vector_store.max_marginal_relevance_search(
                question,
                k=TOP_K,
                fetch_k=FETCH_K,
                lambda_mult=value
            )
        )

    totals = {
        name: {"precision": 0, "hit_rate": 0}
        for name in methods
    }

    evaluated_questions = 0

    for item in dataset:
        question = item["question"]
        relevant_source = item["relevant_source"]
        relevant_pages = item["relevant_pages"]

        print("\n" + "=" * 65)
        print(f"QUESTION: {question}")
        print("=" * 65)

        if relevant_source is None:
            print("ABSTENTION TEST: No relevant source expected.")

            results = vector_store.similarity_search_with_score(
                question,
                k=TOP_K
            )

            for doc, score in results:
                print(
                    f"Page: {doc.metadata.get('page')}, "
                    f"Distance: {score:.4f}, "
                    f"Within threshold: {score <= 1.2}"
                )

            continue

        evaluated_questions += 1

        for name, retrieve in methods.items():
            results = retrieve(question)[:TOP_K]

            precision, hit_rate = calculate_metrics(
                results,
                relevant_source,
                relevant_pages
            )

            totals[name]["precision"] += precision
            totals[name]["hit_rate"] += hit_rate

            retrieved_pages = [
                doc.metadata.get("page") for doc in results
            ]

            print(f"\n{name}")
            print(f"Retrieved pages: {retrieved_pages}")
            print(f"Precision@{TOP_K}: {precision:.2f}")
            print(f"Hit Rate@{TOP_K}: {hit_rate}")

    if evaluated_questions == 0:
        print("No answerable questions found.")
        return

    print("\n" + "=" * 75)
    print("FINAL FAISS VS MMR COMPARISON")
    print("=" * 75)

    print(
        f"{'Method':<15}"
        f"{'Avg Precision@5':<22}"
        f"{'Avg Hit Rate@5':<20}"
    )

    for name, metrics in totals.items():
        avg_precision = (
            metrics["precision"] / evaluated_questions
        )

        avg_hit_rate = (
            metrics["hit_rate"] / evaluated_questions
        )

        print(
            f"{name:<15}"
            f"{avg_precision:<22.2f}"
            f"{avg_hit_rate:<20.2f}"
        )


if __name__ == "__main__":
    evaluate()
