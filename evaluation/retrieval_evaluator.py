
import json
from pathlib import Path
from datetime import datetime, timezone

from backend.services.vector_store import load_vector_store
from backend.services.rag import unified_retrieve

from evaluation.metrics import (
    calculate_retrieval_metrics,
    calculate_mean_metrics,
)


ROOT_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = ROOT_DIR / "tests" / "evaluation_dataset.json"

REPORT_DIR = ROOT_DIR / "evaluation" / "reports"

TOP_K = 5


def prepare_question(item):
    """Include previous conversation context for follow-up questions."""

    question = item["question"]
    context = item.get("context")

    if context:
        return (
            f"{context}\n"
            f"Follow-up question: {question}"
        )

    return question


def evaluate_retrieval():

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    vector_store = load_vector_store()

    question_results = []
    answerable_metrics = []

    unanswerable_results = []

    print("\n" + "=" * 75)
    print("ENTERPRISEIQ - RETRIEVAL EVALUATION")
    print("=" * 75)

    for item in dataset:

        question_id = item["id"]
        question = prepare_question(item)

        expected_source = item.get("relevant_source")
        expected_pages = item.get("relevant_pages", [])

        print("\n" + "-" * 75)
        print(f"Question ID: {question_id}")
        print(f"Question: {question}")

        retrieved_results = unified_retrieve(
            vector_store,
            question
        )

        top_results = retrieved_results[:TOP_K]

        retrieved_sources = [
            {
                "source": doc.metadata.get("source"),
                "page": doc.metadata.get("page"),
                "distance": round(float(distance), 4),
            }
            for doc, distance in top_results
        ]

        result = {
            "id": question_id,
            "category": item["category"],
            "question": question,
            "retrieved_sources": retrieved_sources,
        }

        if expected_source is not None:

            metrics = calculate_retrieval_metrics(
                retrieved_results,
                expected_source,
                expected_pages,
                k=TOP_K,
            )

            result["metrics"] = metrics
            result["evaluation_type"] = "answerable"

            answerable_metrics.append(metrics)

            print(f"Precision@{TOP_K}: {metrics[f'precision@{TOP_K}']}")
            print(f"Recall@{TOP_K}: {metrics[f'recall@{TOP_K}']}")
            print(f"Hit Rate@{TOP_K}: {metrics[f'hit_rate@{TOP_K}']}")
            print(f"MRR: {metrics['reciprocal_rank']}")

        else:

            result["evaluation_type"] = "unanswerable"
            result["retrieved_chunk_count"] = len(retrieved_results)

            unanswerable_results.append(result)

            print("Unanswerable question")
            print("Retrieved chunks:", len(retrieved_results))

        question_results.append(result)

    aggregate_metrics = calculate_mean_metrics(
        answerable_metrics
    )

    report = {
        "evaluation_name": "EnterpriseIQ Retrieval Evaluation",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "retrieval_method": "production_multi_query_retrieval",
        "top_k": TOP_K,
        "dataset_size": len(dataset),
        "answerable_questions": len(answerable_metrics),
        "unanswerable_questions": len(unanswerable_results),
        "aggregate_metrics": aggregate_metrics,
        "question_results": question_results,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORT_DIR / "retrieval_evaluation.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 75)
    print("RETRIEVAL EVALUATION SUMMARY")
    print("=" * 75)

    for metric, value in aggregate_metrics.items():
        print(f"{metric}: {value:.2%}")

    print("\nReport saved to:")
    print(report_path)

    return report


if __name__ == "__main__":
    evaluate_retrieval()
