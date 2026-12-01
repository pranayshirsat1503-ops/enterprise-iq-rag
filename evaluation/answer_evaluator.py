
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from backend.services.rag import answer_question
from backend.services.llm import get_llm


# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_ROOT / "tests" / "evaluation_dataset.json"

REPORT_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "reports"
    / "answer_evaluation.json"
)

JUDGE_MODEL = os.getenv("GROQ_MODEL", "unknown")

# Initialize the configured LLM.
judge_llm = get_llm()


# ==================================================
# DATASET
# ==================================================

def load_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def prepare_question(item):
    """Include previous conversational context for follow-up questions."""

    question = item["question"]
    context = item.get("context")

    if context:
        return f"{context}\n\nFollow-up question: {question}"

    return question


# ==================================================
# ERROR CLASSIFICATION
# ==================================================

def classify_error(error):
    """Classify operational errors without treating them as quality scores."""

    message = str(error).lower()

    if (
        "429" in message
        or "rate_limit" in message
        or "tokens per day" in message
        or "rate limit" in message
    ):
        return "RATE_LIMIT_ERROR"

    if "timeout" in message or "timed out" in message:
        return "TIMEOUT_ERROR"

    if "connection" in message:
        return "CONNECTION_ERROR"

    return "UNKNOWN_ERROR"


# ==================================================
# LLM-AS-A-JUDGE
# ==================================================

def evaluate_answer(question, expected_answer, generated_answer):
    """
    Evaluate relevance and completeness using an independent LLM judge.
    """

    prompt = f"""
You are an independent evaluator assessing an enterprise RAG system.

Evaluate the generated answer against the expected answer.

USER QUESTION:
{question}

EXPECTED ANSWER:
{expected_answer}

GENERATED ANSWER:
{generated_answer}

Evaluate:

1. Relevance:
Does the generated answer directly address the user's question?

2. Completeness:
Does the generated answer cover the important information
contained in the expected answer?

Use scores from 0 to 5.

SCORING:
0 = Completely incorrect or missing
1 = Very poor
2 = Partially correct, major gaps
3 = Mostly correct, some gaps
4 = Good, minor gaps
5 = Fully relevant or complete

Do not reward unsupported information.

Return ONLY valid JSON:

{{
    "relevance_score": 0,
    "completeness_score": 0,
    "reason": "Brief explanation"
}}
"""

    response = judge_llm.invoke(prompt)

    raw_result = response.content.strip()

    # Handle Markdown JSON code fences.
    if raw_result.startswith("```"):
        raw_result = raw_result.split("\n", 1)[1]
        raw_result = raw_result.rsplit("```", 1)[0].strip()

    result = json.loads(raw_result)

    relevance = int(result["relevance_score"])
    completeness = int(result["completeness_score"])

    if not 0 <= relevance <= 5:
        raise ValueError("Invalid relevance score returned by judge")

    if not 0 <= completeness <= 5:
        raise ValueError("Invalid completeness score returned by judge")

    return {
        "relevance_score": relevance,
        "completeness_score": completeness,
        "reason": result.get("reason", "")
    }


# ==================================================
# RESULT HELPERS
# ==================================================

def create_empty_result(item):
    """Create a consistent evaluation result structure."""

    expected_behavior = (
        "ABSTAIN"
        if item.get("relevant_source") is None
        and not item.get("relevant_pages")
        else "ANSWER"
    )

    return {
        "question_id": item["id"],
        "question": prepare_question(item),
        "expected_answer": item.get("expected_answer"),
        "expected_behavior": expected_behavior,
        "generated_answer": None,
        "answerability": "NOT_EVALUATED",
        "retrieved_source_count": None,
        "sources": [],
        "evaluation_status": "PENDING",
        "relevance_score": None,
        "completeness_score": None,
        "relevance_completeness_reason": None,
        "citation_valid": None,
        "claim_verification_valid": None,
        "abstention_correct": None,
        "error_type": None,
        "evaluation_error": None
    }


def extract_validation_results(result, evaluation):
    """Capture citation and claim-verification outcomes."""

    citation_result = result.get("citation_validation")

    if isinstance(citation_result, dict):
        evaluation["citation_valid"] = citation_result.get("valid")

    claim_result = result.get("claim_verification")

    if isinstance(claim_result, dict):
        evaluation["claim_verification_valid"] = (
            claim_result.get("valid")
        )


def is_successfully_completed(item, result):

    expected_behavior = (
        "ABSTAIN"
        if item.get("relevant_source") is None
        and not item.get("relevant_pages")
        else "ANSWER"
    )

    # Preserve successful legacy answer evaluations.
    if expected_behavior == "ANSWER":

        has_scores = (
            result.get("relevance_score") is not None
            and result.get("completeness_score") is not None
        )

        is_sufficient = result.get("answerability") == "SUFFICIENT"

        has_no_error = not result.get("evaluation_error")

        status = result.get("evaluation_status")

        is_completed = (
            status == "COMPLETED"
            or status is None
        )

        return (
            has_scores
            and is_sufficient
            and has_no_error
            and is_completed
        )

    # Only skip abstention questions with explicitly verified results.
    if expected_behavior == "ABSTAIN":

        return (
            result.get("evaluation_status") == "EXPECTED_ABSTENTION"
            and result.get("abstention_correct") is True
        )

    return False


# ==================================================
# EVALUATE ONE QUESTION
# ==================================================

def evaluate_question(item):

    evaluation = create_empty_result(item)
    expected_behavior = evaluation["expected_behavior"]
    question_id = item["id"]
    question = evaluation["question"]

    print("\n" + "=" * 75)
    print(f"Evaluating {question_id}")
    print("Question:", question)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d%H%M%S%f"
    )

    session_id = f"evaluation_{question_id}_{timestamp}"

    # --------------------------------------------------
    # STEP 1: EXECUTE PRODUCTION RAG
    # --------------------------------------------------

    try:
        result = answer_question(
            question=question,
            session_id=session_id
        )

    except Exception as error:

        evaluation["evaluation_status"] = "RETRIEVAL_ERROR"
        evaluation["error_type"] = classify_error(error)
        evaluation["evaluation_error"] = str(error)

        return evaluation

    answer = result.get("answer", "")
    answerability = result.get("answerability", "UNKNOWN")

    evaluation["generated_answer"] = answer
    evaluation["answerability"] = answerability
    # Preserve the actual source metadata returned by production RAG.
    # The citation evaluator uses this to verify document and page coverage.
    sources = result.get("sources") or []
    evaluation["sources"] = sources
    evaluation["retrieved_source_count"] = len(sources)

    extract_validation_results(result, evaluation)

    # --------------------------------------------------
    # STEP 2: HANDLE RAG ERRORS
    # --------------------------------------------------

    operational_errors = {
        "RETRIEVAL_ERROR",
        "EVALUATION_ERROR",
        "GENERATION_FAILED",
        "CITATION_ERROR",
        "CLAIM_VERIFICATION_ERROR"
    }

    if answerability in operational_errors:

        evaluation["evaluation_status"] = answerability

        evaluation["evaluation_error"] = (
            result.get("error")
            or result.get("evaluation_error")
            or f"Production RAG returned {answerability}"
        )

        evaluation["error_type"] = classify_error(
            evaluation["evaluation_error"]
        )

        return evaluation

    # --------------------------------------------------
    # STEP 3: HANDLE INSUFFICIENT EVIDENCE
    # --------------------------------------------------

    if answerability == "INSUFFICIENT":

        if expected_behavior == "ABSTAIN":
            evaluation["evaluation_status"] = "EXPECTED_ABSTENTION"
            evaluation["abstention_correct"] = True

        else:
            evaluation["evaluation_status"] = "RAG_INSUFFICIENT"
            evaluation["abstention_correct"] = False

        return evaluation


    if answerability == "SUFFICIENT" and expected_behavior == "ABSTAIN":

        evaluation["evaluation_status"] = "UNEXPECTED_ANSWER"
        evaluation["abstention_correct"] = False

        return evaluation

    # Unknown or unexpected response.
    if answerability != "SUFFICIENT":

        evaluation["evaluation_status"] = "UNKNOWN_STATUS"
        evaluation["evaluation_error"] = (
            f"Unexpected answerability value: {answerability}"
        )

        return evaluation

    # --------------------------------------------------
    # STEP 4: LLM-AS-A-JUDGE
    # --------------------------------------------------

    if not item.get("expected_answer"):

        evaluation["evaluation_status"] = (
            "NO_EXPECTED_ANSWER"
        )

        return evaluation

    try:

        quality = evaluate_answer(
            question=question,
            expected_answer=item["expected_answer"],
            generated_answer=answer
        )

        evaluation["relevance_score"] = (
            quality["relevance_score"]
        )

        evaluation["completeness_score"] = (
            quality["completeness_score"]
        )

        evaluation["relevance_completeness_reason"] = (
            quality["reason"]
        )

        evaluation["evaluation_status"] = "COMPLETED"

    except Exception as error:

        evaluation["evaluation_status"] = "JUDGE_ERROR"
        evaluation["error_type"] = classify_error(error)
        evaluation["evaluation_error"] = str(error)

    print("Answerability:", evaluation["answerability"])
    print("Status:", evaluation["evaluation_status"])
    print("Relevance:", evaluation["relevance_score"])
    print("Completeness:", evaluation["completeness_score"])
    print("Citation valid:", evaluation["citation_valid"])
    print(
        "Claim verification:",
        evaluation["claim_verification_valid"]
    )

    return evaluation


# ==================================================
# REPORT PERSISTENCE
# ==================================================

def load_existing_report():

    if not REPORT_PATH.exists():
        return {}

    try:
        with open(REPORT_PATH, "r", encoding="utf-8") as file:
            report = json.load(file)

        print("\nExisting evaluation report found.")

        return report

    except (json.JSONDecodeError, OSError) as error:

        print("Could not read existing report:", error)
        print("Starting a new report without overwriting the old file.")

        return {}


def save_report(results):

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {
        "evaluation_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "evaluation_method": (
            "production_rag_with_resumable_llm_judge"
        ),

        "judge_model": JUDGE_MODEL,

        "summary": calculate_summary(results),

        "results": results
    }

    temporary_path = REPORT_PATH.with_suffix(".tmp")

    with open(
        temporary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Replace report only after the complete JSON was written.
    os.replace(temporary_path, REPORT_PATH)


# ==================================================
# SUMMARY METRICS
# ==================================================

def calculate_pass_rate(results, field):

    evaluated = [
        item[field]
        for item in results
        if item.get(field) is not None
    ]

    if not evaluated:
        return None

    passed = sum(value is True for value in evaluated)

    return round((passed / len(evaluated)) * 100, 2)


def calculate_summary(results):

    evaluated_answers = [
        item
        for item in results
        if item.get("evaluation_status") == "COMPLETED"
        and item.get("relevance_score") is not None
        and item.get("completeness_score") is not None
    ]

    def average(field):

        if not evaluated_answers:
            return None

        return round(
            sum(item[field] for item in evaluated_answers)
            / len(evaluated_answers),
            2
        )

    status_counts = {}

    for item in results:
        status = item.get("evaluation_status", "UNKNOWN")
        status_counts[status] = status_counts.get(status, 0) + 1

    return {
        "total_questions": len(results),

        "evaluated_answerable_questions": len(
            evaluated_answers
        ),

        "expected_abstentions": status_counts.get(
            "EXPECTED_ABSTENTION", 0
        ),

        "genuine_insufficient_evidence": status_counts.get(
            "RAG_INSUFFICIENT", 0
        ),

        "average_relevance_score": average(
            "relevance_score"
        ),

        "average_completeness_score": average(
            "completeness_score"
        ),

        "citation_validation_pass_rate": calculate_pass_rate(
            results,
            "citation_valid"
        ),

        "claim_verification_pass_rate": calculate_pass_rate(
            results,
            "claim_verification_valid"
        ),

        "status_counts": status_counts,
        "expected_abstention_questions": sum(
        item.get("expected_behavior") == "ABSTAIN"
        for item in results
    ),

    "correct_abstentions": sum(
        item.get("abstention_correct") is True
        for item in results
    ),

    "incorrect_abstentions": sum(
        item.get("abstention_correct") is False
        for item in results
    ),

    "abstention_accuracy": (
        round(
            sum(item.get("abstention_correct") is True for item in results)
            / sum(item.get("expected_behavior") == "ABSTAIN" for item in results)
            * 100,
            2
        )
        if any(item.get("expected_behavior") == "ABSTAIN" for item in results)
        else None
    ),
    }


# ==================================================
# MAIN RESUMABLE EVALUATION RUNNER
# ==================================================

def main():

    dataset = load_dataset()
    previous_report = load_existing_report()

    # Index previous results by question ID.
    previous_results = {
        item["question_id"]: item
        for item in previous_report.get("results", [])
        if item.get("question_id")
    }

    results_by_id = {}

    # Preserve previous results before processing anything.
    for item in dataset:

        question_id = item["id"]
        previous = previous_results.get(question_id)

        if previous:
            results_by_id[question_id] = previous
        else:
            results_by_id[question_id] = create_empty_result(item)

    print("\n" + "=" * 75)
    print("ENTERPRISEIQ - RESUMABLE ANSWER QUALITY EVALUATION")
    print("=" * 75)

    skipped = 0
    processed = 0

    for item in dataset:

        question_id = item["id"]
        previous = results_by_id[question_id]

        # Skip successfully evaluated questions.
        if is_successfully_completed(item, previous):

            skipped += 1

            print(
                f"\nSkipping {question_id}: "
                f"already evaluated successfully "
                f"({previous.get('evaluation_status')})"
            )

            continue

        print(f"\nProcessing {question_id}...")

        evaluation = evaluate_question(item)

        results_by_id[question_id] = evaluation

        processed += 1

        # Save after EVERY question.
        current_results = [
            results_by_id[dataset_item["id"]]
            for dataset_item in dataset
        ]

        save_report(current_results)

        print(
            f"Saved progress: {processed} question(s) "
            f"processed in this run."
        )

        # If quota is exhausted, stop making additional API calls.
        if evaluation.get("error_type") == "RATE_LIMIT_ERROR":

            print("\nGroq rate limit reached.")
            print("Stopping evaluation to preserve remaining API quota.")
            break

    # Save final report, preserving unprocessed previous results.
    final_results = [
        results_by_id[item["id"]]
        for item in dataset
    ]

    save_report(final_results)

    summary = calculate_summary(final_results)

    print("\n" + "=" * 75)
    print("ANSWER EVALUATION SUMMARY")
    print("=" * 75)

    print("Processed this run:", processed)
    print("Skipped completed questions:", skipped)

    print("\nSummary:")
    print(json.dumps(summary, indent=4))

    print("\nReport saved to:")
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
