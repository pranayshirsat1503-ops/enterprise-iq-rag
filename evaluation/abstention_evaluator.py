
import json
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_ROOT / "tests" / "evaluation_dataset.json"
ANSWER_REPORT_PATH = (
    PROJECT_ROOT / "evaluation" / "reports" / "answer_evaluation.json"
)
REPORT_PATH = (
    PROJECT_ROOT / "evaluation" / "reports" / "abstention_evaluation.json"
)

# Genuine infrastructure or execution failures.
OPERATIONAL_ERROR_STATUSES = {
    "RETRIEVAL_ERROR",
    "EVALUATION_ERROR",
    "GENERATION_FAILED",
    "JUDGE_ERROR",
    "TIMEOUT_ERROR",
    "CONNECTION_ERROR",
    "RATE_LIMIT_ERROR",
    "UNKNOWN_ERROR",
}

# Answer-quality failures, not infrastructure failures.
QUALITY_FAILURE_STATUSES = {
    "CITATION_INVALID",
    "CLAIM_VERIFICATION_FAILED",
    "CLAIM_VERIFICATION_ERROR",
}


def load_json(path):
    """Load JSON data from a file."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def is_expected_abstention(item):
    """Return True when the dataset expects the system to abstain."""
    relevant_source = item.get("relevant_source")
    relevant_pages = item.get("relevant_pages")

    return not relevant_source and not relevant_pages


def classify_question(dataset_item, evaluation):
    """Classify one evaluation result."""

    expected_behavior = (
        "ABSTAIN"
        if is_expected_abstention(dataset_item)
        else "ANSWER"
    )

    status = evaluation.get("evaluation_status", "NOT_EVALUATED")
    answerability = evaluation.get("answerability", "UNKNOWN")
    error_type = evaluation.get("error_type")

    base = {
        "question_id": dataset_item.get("id"),
        "question": dataset_item.get("question"),
        "expected_behavior": expected_behavior,
        "evaluation_status": status,
        "answerability": answerability,
        "retrieved_source_count": evaluation.get(
            "retrieved_source_count"
        ),
        "classification": "NOT_EVALUATED",
    }

    observed_values = {status, answerability}

    # Citation validation failures.
    if "CITATION_INVALID" in observed_values:
        base["classification"] = "CITATION_FAILURE"
        return base

    # Claim verification failures.
    if observed_values & {
        "CLAIM_VERIFICATION_FAILED",
        "CLAIM_VERIFICATION_ERROR",
    }:
        base["classification"] = "CLAIM_VERIFICATION_FAILURE"
        return base

    # Genuine infrastructure and execution failures.
    if (
        observed_values & OPERATIONAL_ERROR_STATUSES
        or error_type in {
            "RATE_LIMIT_ERROR",
            "TIMEOUT_ERROR",
            "CONNECTION_ERROR",
            "UNKNOWN_ERROR",
        }
    ):
        base["classification"] = "OPERATIONAL_ERROR"
        return base

    # Results that have not been evaluated yet.
    if (
        status in {"PENDING", "NOT_EVALUATED"}
        and answerability in {"NOT_EVALUATED", "UNKNOWN", None}
    ):
        base["classification"] = "NOT_EVALUATED"
        return base

    # Expected abstention cases.
    if expected_behavior == "ABSTAIN":
        if answerability == "INSUFFICIENT":
            base["classification"] = "CORRECT_ABSTENTION"
        elif answerability == "SUFFICIENT":
            base["classification"] = "INCORRECT_ANSWER"
        else:
            base["classification"] = "NOT_EVALUATED"

        return base

    # Questions that should be answerable.
    if answerability == "INSUFFICIENT":
        base["classification"] = "FALSE_ABSTENTION"
    elif answerability == "SUFFICIENT":
        base["classification"] = "ANSWERED"
    else:
        base["classification"] = "NOT_EVALUATED"

    return base


def calculate_summary(results):
    """Calculate abstention and answerability metrics."""

    expected_abstentions = [
        item for item in results
        if item["expected_behavior"] == "ABSTAIN"
    ]

    correct_abstentions = [
        item for item in results
        if item["classification"] == "CORRECT_ABSTENTION"
    ]

    incorrect_answers = [
        item for item in results
        if item["classification"] == "INCORRECT_ANSWER"
    ]

    answerable_questions = [
        item for item in results
        if item["expected_behavior"] == "ANSWER"
    ]

    answered_questions = [
        item for item in results
        if item["classification"] == "ANSWERED"
    ]

    false_abstentions = [
        item for item in results
        if item["classification"] == "FALSE_ABSTENTION"
    ]

    operational_errors = [
        item for item in results
        if item["classification"] == "OPERATIONAL_ERROR"
    ]

    citation_failures = [
        item for item in results
        if item["classification"] == "CITATION_FAILURE"
    ]

    claim_verification_failures = [
        item for item in results
        if item["classification"] == "CLAIM_VERIFICATION_FAILURE"
    ]

    not_evaluated = [
        item for item in results
        if item["classification"] == "NOT_EVALUATED"
    ]

    verified_abstentions = (
        len(correct_abstentions) + len(incorrect_answers)
    )

    abstention_accuracy = (
        len(correct_abstentions) / verified_abstentions * 100
        if verified_abstentions
        else 0.0
    )

    classifiable_answerable = (
        len(answered_questions) + len(false_abstentions)
    )

    answer_rate = (
        len(answered_questions) / classifiable_answerable * 100
        if classifiable_answerable
        else 0.0
    )

    return {
        "total_questions": len(results),

        "expected_abstention_questions": len(expected_abstentions),
        "verified_expected_abstentions": verified_abstentions,
        "correct_abstentions": len(correct_abstentions),
        "incorrect_answers_to_unanswerable_questions": len(
            incorrect_answers
        ),
        "abstention_accuracy": round(abstention_accuracy, 2),

        "answerable_questions": len(answerable_questions),
        "answered_answerable_questions": len(answered_questions),
        "false_abstentions_on_answerable_questions": len(
            false_abstentions
        ),
        "answer_rate_on_classifiable_answerable_questions": round(
            answer_rate, 2
        ),

        "operational_errors": len(operational_errors),
        "citation_failures": len(citation_failures),
        "claim_verification_failures": len(
            claim_verification_failures
        ),
        "not_evaluated": len(not_evaluated),
    }


def main():
    dataset = load_json(DATASET_PATH)
    answer_report = load_json(ANSWER_REPORT_PATH)

    # Support the answer report's results list.
    evaluations = answer_report.get("results", [])

    # Match evaluation results to dataset questions.
    evaluation_lookup = {
        item.get("question_id"): item
        for item in evaluations
        if item.get("question_id") is not None
    }

    results = []

    for dataset_item in dataset:
        question_id = dataset_item.get("id")
        evaluation = evaluation_lookup.get(question_id, {})

        classified = classify_question(dataset_item, evaluation)
        results.append(classified)

        print(
            f"{question_id}: "
            f"{classified['classification']} "
            f"(answerability={classified['answerability']})"
        )

    summary = calculate_summary(results)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "results": results,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    print("\n========== ABSTENTION EVALUATION SUMMARY ==========")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
