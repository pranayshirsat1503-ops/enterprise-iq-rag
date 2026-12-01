
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from backend.services.vector_store import load_vector_store
from sentence_transformers import CrossEncoder

DATASET_PATH = ROOT_DIR / "tests" / "evaluation_dataset.json"

TOP_K = 5
FETCH_K = 20

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def retrieve_faiss(vector_store, question):
    return vector_store.similarity_search(
        question,
        k=TOP_K
    )


def retrieve_reranked(vector_store, reranker, question):
    # Retrieve 20 candidate chunks from FAISS.
    candidates = vector_store.similarity_search(
        question,
        k=FETCH_K
    )

    # Score each question-document pair.
    pairs = [
        [question, doc.page_content]
        for doc in candidates
    ]

    scores = reranker.predict(pairs)

    # Sort by descending cross-encoder score.
    scored_documents = sorted(
        zip(scores, candidates),
        key=lambda item: item[0],
        reverse=True
    )

    return [
        doc for score, doc in scored_documents[:TOP_K]
    ]


def calculate_metrics(results, relevant_source, relevant_pages):
    relevant_results = [
        doc for doc in results[:TOP_K]
        if (
            doc.metadata.get("source") == relevant_source
            and doc.metadata.get("page") in relevant_pages
        )
    ]

    precision = len(relevant_results) / TOP_K
    hit_rate = int(len(relevant_results) > 0)

    unique_relevant_pages = {
        doc.metadata.get("page")
        for doc in relevant_results
    }

    return (
        precision,
        hit_rate,
        len(unique_relevant_pages)
    )


def main():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    print("Loading FAISS vector store...")
    vector_store = load_vector_store()

    print("Loading cross-encoder...")
    reranker = CrossEncoder(RERANKER_MODEL)

    methods = {
        "FAISS": lambda question: retrieve_faiss(
            vector_store, question
        ),
        "RERANKED": lambda question: retrieve_reranked(
            vector_store, reranker, question
        )
    }

    totals = {
        name: {
            "precision": 0,
            "hit_rate": 0,
            "unique_pages": 0
        }
        for name in methods
    }

    evaluated_questions = 0

    for item in dataset:
        question = item["question"]
        source = item["relevant_source"]
        pages = item["relevant_pages"]

        print("\n" + "=" * 70)
        print(f"QUESTION: {question}")
        print("=" * 70)

        # Keep unsupported questions separate.
        if source is None:
            print("ABSTENTION TEST")

            results = vector_store.similarity_search_with_score(
                question,
                k=TOP_K
            )

            for doc, distance in results:
                print(
                    f"Page: {doc.metadata.get('page')} | "
                    f"Distance: {distance:.4f} | "
                    f"Within threshold: {distance <= 1.2}"
                )

            continue

        evaluated_questions += 1

        for name, retrieve in methods.items():
            results = retrieve(question)[:TOP_K]

            precision, hit_rate, unique_pages = calculate_metrics(
                results,
                source,
                pages
            )

            totals[name]["precision"] += precision
            totals[name]["hit_rate"] += hit_rate
            totals[name]["unique_pages"] += unique_pages

            retrieved_pages = [
                doc.metadata.get("page")
                for doc in results
            ]

            print(f"\n{name}")
            print(f"Retrieved pages: {retrieved_pages}")
            print(f"Precision@5: {precision:.2f}")
            print(f"Hit Rate@5: {hit_rate}")
            print(f"Unique relevant pages: {unique_pages}")

    if evaluated_questions == 0:
        print("No answerable questions found.")
        return

    print("\n" + "=" * 85)
    print("FINAL FAISS VS RERANKING EVALUATION")
    print("=" * 85)

    print(
        f"{'Method':<15}"
        f"{'Precision@5':<18}"
        f"{'Hit Rate@5':<16}"
        f"{'Avg Unique Pages':<20}"
    )

    for name, metrics in totals.items():
        avg_precision = (
            metrics["precision"] / evaluated_questions
        )

        avg_hit_rate = (
            metrics["hit_rate"] / evaluated_questions
        )

        avg_unique_pages = (
            metrics["unique_pages"] / evaluated_questions
        )

        print(
            f"{name:<15}"
            f"{avg_precision:<18.2f}"
            f"{avg_hit_rate:<16.2f}"
            f"{avg_unique_pages:<20.2f}"
        )


if __name__ == "__main__":
    main()
