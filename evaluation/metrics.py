
from pathlib import Path


def normalize_page(page):
    """Normalize page values to integers where possible."""

    try:
        return int(page) if page is not None else None
    except (ValueError, TypeError):
        return None


def extract_document(result):
    """
    Support both retrieval formats:
    1. (Document, distance)
    2. Document
    """

    if isinstance(result, tuple):
        return result[0]

    return result


def is_relevant(document, relevant_source, relevant_pages):
    """Check whether a document matches the expected source and page."""

    metadata = document.metadata

    source = metadata.get("source")
    page = normalize_page(metadata.get("page"))

    normalized_pages = {
        normalize_page(item)
        for item in relevant_pages
    }

    return (
        source == relevant_source
        and page in normalized_pages
    )


def calculate_retrieval_metrics(
    results,
    relevant_source,
    relevant_pages,
    k=5
):
    """
    Calculate retrieval metrics at K.

    Precision@K:
        Relevant chunks in top K / K.

    Recall@K:
        Unique relevant pages retrieved in top K /
        total expected relevant pages.

    Hit Rate@K:
        1 if at least one relevant chunk is retrieved,
        otherwise 0.

    Reciprocal Rank:
        1 / rank of first relevant result,
        otherwise 0.
    """

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if relevant_source is None or not relevant_pages:
        raise ValueError(
            "Relevant source and pages are required."
        )

    expected_pages = {
        normalize_page(page)
        for page in relevant_pages
    }

    expected_pages.discard(None)

    if not expected_pages:
        raise ValueError("No valid relevant pages provided.")

    top_results = results[:k]

    relevant_count = 0
    retrieved_relevant_pages = set()
    reciprocal_rank = 0.0

    for rank, result in enumerate(top_results, start=1):

        document = extract_document(result)

        if is_relevant(
            document,
            relevant_source,
            expected_pages
        ):
            relevant_count += 1

            page = normalize_page(
                document.metadata.get("page")
            )

            retrieved_relevant_pages.add(page)

            if reciprocal_rank == 0.0:
                reciprocal_rank = 1.0 / rank

    precision = relevant_count / k

    recall = (
        len(retrieved_relevant_pages)
        / len(expected_pages)
    )

    hit_rate = int(relevant_count > 0)

    return {
        f"precision@{k}": round(precision, 4),
        f"recall@{k}": round(recall, 4),
        f"hit_rate@{k}": hit_rate,
        "reciprocal_rank": round(reciprocal_rank, 4),
        "relevant_chunks": relevant_count,
        "relevant_pages_retrieved": len(
            retrieved_relevant_pages
        ),
        "expected_relevant_pages": len(expected_pages)
    }


def calculate_mean_metrics(question_metrics):
    """Calculate average metrics across evaluated questions."""

    if not question_metrics:
        return {}

    metric_keys = [
        key
        for key in question_metrics[0]
        if (
            key.startswith("precision@")
            or key.startswith("recall@")
            or key.startswith("hit_rate@")
            or key == "reciprocal_rank"
        )
    ]

    averages = {}

    for key in metric_keys:
        averages[key] = round(
            sum(item[key] for item in question_metrics)
            / len(question_metrics),
            4
        )

    return averages
