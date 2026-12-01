
import pytest

from langchain_core.documents import Document

from evaluation.metrics import (
    calculate_retrieval_metrics,
    calculate_mean_metrics,
)


def create_document(source, page):
    return Document(
        page_content=f"Content from page {page}",
        metadata={
            "source": source,
            "page": page
        }
    )


def test_perfect_retrieval_metrics():

    results = [
        create_document("guide.pdf", 1),
        create_document("guide.pdf", 2),
        create_document("guide.pdf", 3),
    ]

    metrics = calculate_retrieval_metrics(
        results,
        "guide.pdf",
        [1, 2, 3],
        k=3
    )

    assert metrics["precision@3"] == 1.0
    assert metrics["recall@3"] == 1.0
    assert metrics["hit_rate@3"] == 1
    assert metrics["reciprocal_rank"] == 1.0


def test_partial_retrieval_metrics():

    results = [
        create_document("guide.pdf", 1),
        create_document("other.pdf", 2),
        create_document("guide.pdf", 3),
    ]

    metrics = calculate_retrieval_metrics(
        results,
        "guide.pdf",
        [1, 2, 3, 4],
        k=4
    )

    assert metrics["precision@4"] == 0.5
    assert metrics["recall@4"] == 0.5
    assert metrics["hit_rate@4"] == 1
    assert metrics["reciprocal_rank"] == 1.0


def test_no_relevant_documents():

    results = [
        create_document("other.pdf", 1),
        create_document("other.pdf", 2),
    ]

    metrics = calculate_retrieval_metrics(
        results,
        "guide.pdf",
        [1, 2],
        k=3
    )

    assert metrics["precision@3"] == 0.0
    assert metrics["recall@3"] == 0.0
    assert metrics["hit_rate@3"] == 0
    assert metrics["reciprocal_rank"] == 0.0


def test_reciprocal_rank_uses_first_relevant_position():

    results = [
        create_document("other.pdf", 1),
        create_document("guide.pdf", 2),
        create_document("guide.pdf", 3),
    ]

    metrics = calculate_retrieval_metrics(
        results,
        "guide.pdf",
        [2, 3],
        k=3
    )

    assert metrics["reciprocal_rank"] == 0.5


def test_duplicate_chunks_do_not_inflate_recall():

    results = [
        create_document("guide.pdf", 1),
        create_document("guide.pdf", 1),
        create_document("guide.pdf", 2),
    ]

    metrics = calculate_retrieval_metrics(
        results,
        "guide.pdf",
        [1, 2, 3],
        k=3
    )

    assert metrics["precision@3"] == 1.0
    assert metrics["recall@3"] == pytest.approx(0.6667)


def test_tuple_retrieval_results():

    results = [
        (create_document("guide.pdf", 1), 0.25),
        (create_document("guide.pdf", 2), 0.35),
    ]

    metrics = calculate_retrieval_metrics(
        results,
        "guide.pdf",
        [1, 2],
        k=2
    )

    assert metrics["precision@2"] == 1.0
    assert metrics["recall@2"] == 1.0


def test_invalid_k():

    with pytest.raises(ValueError):
        calculate_retrieval_metrics(
            [],
            "guide.pdf",
            [1],
            k=0
        )


def test_mean_metrics():

    question_metrics = [
        {
            "precision@5": 0.8,
            "recall@5": 0.6,
            "hit_rate@5": 1,
            "reciprocal_rank": 1.0,
        },
        {
            "precision@5": 0.4,
            "recall@5": 0.8,
            "hit_rate@5": 1,
            "reciprocal_rank": 0.5,
        },
    ]

    averages = calculate_mean_metrics(question_metrics)

    assert averages["precision@5"] == 0.6
    assert averages["recall@5"] == 0.7
    assert averages["hit_rate@5"] == 1.0
    assert averages["reciprocal_rank"] == 0.75


def test_mean_metrics_empty_input():

    assert calculate_mean_metrics([]) == {}
