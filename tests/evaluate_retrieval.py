
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from backend.services.vector_store import load_vector_store
from backend.services.rag import (
    retrieve_documents,
    format_documents,
    check_evidence_sufficiency
)


# --------------------------------
# Evaluation configuration
# --------------------------------

DATASET_PATH = ROOT_DIR / "tests" / "evaluation_dataset.json"

TOP_K = 5


# --------------------------------
# Question preparation
# --------------------------------

def prepare_question(item):
    """Include previous context for follow-up questions."""

    question = item["question"]
    context = item.get("context")

    if context:
        return (
            f"{context}\n"
            f"Follow-up question: {question}"
        )

    return question


# --------------------------------
# Retrieval metrics
# --------------------------------

def calculate_metrics(results, source, pages):
    """Calculate Precision@K and Hit Rate@K."""

    relevant_count = 0

    for doc, distance in results[:TOP_K]:

        doc_source = doc.metadata.get("source")
        doc_page = doc.metadata.get("page")

        try:
            doc_page = int(doc_page) if doc_page is not None else None
        except (ValueError, TypeError):
            doc_page = None

        if doc_source == source and doc_page in pages:
            relevant_count += 1

    precision = relevant_count / TOP_K
    hit_rate = int(relevant_count > 0)

    return precision, hit_rate


# --------------------------------
# Evidence evaluation
# --------------------------------

def evaluate_evidence(question, retrieved_results):
    """
    Check whether retrieved documents contain sufficient evidence.

    No retrieved documents means insufficient evidence.
    """

    if not retrieved_results:
        return False

    documents = [
        doc for doc, distance in retrieved_results
    ]

    context = format_documents(documents)

    try:

        return check_evidence_sufficiency(
            question,
            context
        )

    except Exception as error:

        print("Evidence evaluation failed:", error)

        # Fail safely.
        return False


# --------------------------------
# Main evaluation
# --------------------------------

def evaluate():

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    vector_store = load_vector_store()

    # Overall metrics
    retrieval_precision = 0
    retrieval_hit_rate = 0
    retrieval_count = 0

    evidence_correct = 0
    answerable_correct = 0
    unanswerable_correct = 0

    answerable_total = 0
    unanswerable_total = 0

    print("\n" + "=" * 80)
    print("ENTERPRISEIQ - RAG EVALUATION")
    print("=" * 80)

    for item in dataset:

        question_id = item["id"]
        category = item["category"]
        question = prepare_question(item)

        # Dataset ground truth
        expected_answerable = (
            item["relevant_source"] is not None
        )

        expected_decision = (
            "SUFFICIENT"
            if expected_answerable
            else "INSUFFICIENT"
        )

        print("\n" + "=" * 80)
        print(f"{question_id} | CATEGORY: {category}")
        print(f"QUESTION: {question}")
        print("=" * 80)

        # Step 1: Production FAISS retrieval
        retrieved_results = retrieve_documents(
            vector_store,
            question
        )

        print(
            f"\nRetrieved chunks: {len(retrieved_results)}"
        )

        for doc, distance in retrieved_results:

            print("\n--- RETRIEVED CONTENT ---")
            print("Page:", doc.metadata.get("page"))
            print("Distance:", round(float(distance), 4))
            print(doc.page_content)

        # Step 2: Retrieval metrics
        if expected_answerable:

            precision, hit_rate = calculate_metrics(
                retrieved_results,
                item["relevant_source"],
                item["relevant_pages"]
            )

            retrieval_precision += precision
            retrieval_hit_rate += hit_rate
            retrieval_count += 1

            print(f"Precision@{TOP_K}: {precision:.2f}")
            print(f"Hit Rate@{TOP_K}: {hit_rate}")

        # Step 3: Evidence sufficiency check
        evidence_is_sufficient = evaluate_evidence(
            question,
            retrieved_results
        )

        actual_decision = (
            "SUFFICIENT"
            if evidence_is_sufficient
            else "INSUFFICIENT"
        )

        print(f"\nExpected decision: {expected_decision}")
        print(f"Actual decision:   {actual_decision}")

        # Step 4: Classification metrics
        is_correct = (
            evidence_is_sufficient == expected_answerable
        )

        if is_correct:
            evidence_correct += 1

        if expected_answerable:

            answerable_total += 1

            if evidence_is_sufficient:
                answerable_correct += 1

        else:

            unanswerable_total += 1

            if not evidence_is_sufficient:
                unanswerable_correct += 1

        print(
            "Evaluation result:",
            "PASS" if is_correct else "FAIL"
        )

    # --------------------------------
    # Final report
    # --------------------------------

    total_questions = len(dataset)

    print("\n" + "=" * 80)
    print("FINAL RAG EVALUATION REPORT")
    print("=" * 80)

    if retrieval_count:

        print("\nRETRIEVAL PERFORMANCE")

        print(
            f"Average Precision@{TOP_K}: "
            f"{retrieval_precision / retrieval_count:.2%}"
        )

        print(
            f"Average Hit Rate@{TOP_K}: "
            f"{retrieval_hit_rate / retrieval_count:.2%}"
        )

    print("\nEVIDENCE CLASSIFICATION PERFORMANCE")

    print(
        f"Correct classifications: "
        f"{evidence_correct}/{total_questions}"
    )

    print(
        f"Evidence classification accuracy: "
        f"{evidence_correct / total_questions:.2%}"
    )

    print("\nANSWERABILITY PERFORMANCE")

    if answerable_total:

        print(
            f"Answerable questions correctly accepted: "
            f"{answerable_correct}/{answerable_total}"
        )

        print(
            f"Answerable question accuracy: "
            f"{answerable_correct / answerable_total:.2%}"
        )

    if unanswerable_total:

        print(
            f"Unanswerable questions correctly rejected: "
            f"{unanswerable_correct}/{unanswerable_total}"
        )

        print(
            f"Correct abstention rate: "
            f"{unanswerable_correct / unanswerable_total:.2%}"
        )

    print("\n" + "=" * 80)
    print("EVALUATION COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    evaluate()
