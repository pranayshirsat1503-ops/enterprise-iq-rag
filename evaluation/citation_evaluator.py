
import json
from datetime import datetime, timezone
from pathlib import Path


# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_ROOT / "tests" / "evaluation_dataset.json"

ANSWER_REPORT_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "reports"
    / "answer_evaluation.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "reports"
    / "citation_evaluation.json"
)


# ==================================================
# LOAD DATA
# ==================================================

def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


# ==================================================
# CITATION EVALUATION
# ==================================================

def evaluate_citation(item, dataset_item):
    """
    Evaluate citation validation and source-page coverage.

    Uses existing production citation-validation results.
    Does not call an LLM.
    """

    question_id = item.get("question_id")

    expected_source = dataset_item.get("relevant_source")
    expected_pages = {
        int(page)
        for page in dataset_item.get("relevant_pages", [])
    }

    result = {
        "question_id": question_id,
        "expected_source": expected_source,
        "expected_pages": sorted(expected_pages),
        "citation_valid": item.get("citation_valid"),
        "retrieved_source_count": item.get("retrieved_source_count"),
        "source_metadata_available": False,
        "source_match": None,
        "relevant_pages_retrieved": [],
        "page_coverage": None,
        "citation_status": "NOT_EVALUATED",
        "error": None
    }

    # Unanswerable questions are not expected to cite
    # an authoritative answer.
    if expected_source is None and not expected_pages:

        result["citation_status"] = (
            "NOT_APPLICABLE_ABSTENTION"
            if item.get("evaluation_status") == "EXPECTED_ABSTENTION"
            else "ABSTENTION_NOT_VERIFIED"
        )

        return result

    # Recognize answers that were generated but failed later validation.
    GENERATED_ANSWER_STATUSES = {
        "SUFFICIENT",
        "CITATION_INVALID",
        "CLAIM_VERIFICATION_FAILED",
        "CLAIM_VERIFICATION_ERROR",
    }

    if item.get("answerability") not in GENERATED_ANSWER_STATUSES:
        result["citation_status"] = "ANSWER_NOT_GENERATED"
        return result

    # Production citation validation.
    if item.get("citation_valid") is None:

        result["citation_status"] = "VALIDATION_UNAVAILABLE"
        result["error"] = (
            "Production citation validation result is missing."
        )

        return result

    # Retrieve source metadata if it was saved by the
    # answer evaluator.
    sources = item.get("sources")

    if not isinstance(sources, list):

        result["citation_status"] = (
            "VALIDATION_ONLY_SOURCE_METADATA_MISSING"
            if item.get("citation_valid") is True
            else "CITATION_INVALID"
        )

        return result

    result["source_metadata_available"] = True

    # Check expected source.
    matching_sources = [
        source
        for source in sources
        if expected_source.lower()
        in str(source.get("source", "")).lower()
    ]

    result["source_match"] = bool(matching_sources)

    # Check expected pages.
    retrieved_pages = set()

    for source in matching_sources:

        page = source.get("page")

        if page is not None:

            try:
                retrieved_pages.add(int(page))
            except (TypeError, ValueError):
                continue

    relevant_pages = retrieved_pages.intersection(expected_pages)

    result["relevant_pages_retrieved"] = sorted(relevant_pages)

    if expected_pages:

        result["page_coverage"] = round(
            len(relevant_pages) / len(expected_pages),
            4
        )

    # Final deterministic status.
    if not item.get("citation_valid"):

        result["citation_status"] = "CITATION_INVALID"

    elif not result["source_match"]:

        result["citation_status"] = "EXPECTED_SOURCE_MISSING"

    elif not relevant_pages:

        result["citation_status"] = "EXPECTED_PAGES_MISSING"

    elif expected_pages.issubset(retrieved_pages):

        result["citation_status"] = "FULL_PAGE_COVERAGE"

    else:

        result["citation_status"] = "PARTIAL_PAGE_COVERAGE"

    return result


# ==================================================
# SUMMARY
# ==================================================


def calculate_summary(results):

    applicable = [
        item
        for item in results
        if item.get("expected_source") is not None
        and item.get("expected_pages")
    ]

    validated = [
        item
        for item in applicable
        if item.get("citation_valid") is not None
    ]

    valid_citations = [
        item
        for item in validated
        if item.get("citation_valid") is True
    ]

    metadata_available = [
        item
        for item in applicable
        if item.get("source_metadata_available")
    ]

    fully_covered = [
        item
        for item in metadata_available
        if item.get("citation_status") == "FULL_PAGE_COVERAGE"
    ]

    return {
        "total_questions": len(results),
        "citation_applicable_questions": len(applicable),
        "citation_validation_available": len(validated),
        "citation_validation_passed": len(valid_citations),

        "citation_validation_pass_rate": (
            round(len(valid_citations) / len(validated) * 100, 2)
            if validated else None
        ),

        "source_metadata_available": len(metadata_available),
        "full_page_coverage_count": len(fully_covered),

        "full_page_coverage_rate": (
            round(len(fully_covered) / len(metadata_available) * 100, 2)
            if metadata_available else None
        ),

        "source_metadata_missing": (
            len(applicable) - len(metadata_available)
        ),

        "expected_abstention_questions": (
            len(results) - len(applicable)
        )
    }



# ==================================================
# MAIN
# ==================================================

def main():

    dataset = load_json(DATASET_PATH)
    answer_report = load_json(ANSWER_REPORT_PATH)

    dataset_by_id = {
        item["id"]: item
        for item in dataset
    }

    evaluations = []

    for item in answer_report.get("results", []):

        question_id = item.get("question_id")
        dataset_item = dataset_by_id.get(question_id)

        if dataset_item is None:
            continue

        evaluation = evaluate_citation(
            item,
            dataset_item
        )

        evaluations.append(evaluation)

        print(
            question_id,
            "->",
            evaluation["citation_status"]
        )

    summary = calculate_summary(evaluations)

    report = {
        "evaluation_timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "evaluation_method": (
            "deterministic_citation_validation_and_page_coverage"
        ),

        "summary": summary,

        "results": evaluations
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 65)
    print("ENTERPRISEIQ - CITATION EVALUATION")
    print("=" * 65)

    print(json.dumps(summary, indent=4))

    print("\nReport saved to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
