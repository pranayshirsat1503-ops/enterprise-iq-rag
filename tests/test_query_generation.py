
from types import SimpleNamespace

from backend.services import rag


def test_query_generation_preserves_original_context(monkeypatch):
    """Valid queries should preserve the original question's context."""

    generated = """
    What is the annual leave entitlement under the provided policy?
    How many unused annual leave days can employees carry forward?
    What rules apply to carrying forward unused annual leave?
    """

    monkeypatch.setattr(
        rag,
        "get_llm",
        lambda: SimpleNamespace(
            invoke=lambda prompt: SimpleNamespace(content=generated)
        ),
    )

    question = (
        "What is the annual leave entitlement, "
        "and how many days can employees carry forward?"
    )

    queries = rag.generate_search_queries(question)

    assert len(queries) == 3
    assert all(isinstance(query, str) for query in queries)


def test_query_generation_rejects_invented_country(monkeypatch):
    """Queries introducing an unsupported country must be rejected."""

    generated = """
    What is the statutory annual leave entitlement in the UK?
    How does UK employment law regulate annual leave?
    What are UK employment contract carry-forward requirements?
    """

    monkeypatch.setattr(
        rag,
        "get_llm",
        lambda: SimpleNamespace(
            invoke=lambda prompt: SimpleNamespace(content=generated)
        ),
    )

    question = (
        "What is the annual leave entitlement, "
        "and how many days can employees carry forward?"
    )

    queries = rag.generate_search_queries(question)

    assert queries == [question]


def test_query_generation_fallback_on_invalid_output(monkeypatch):
    """Invalid model output should fall back to the original question."""

    monkeypatch.setattr(
        rag,
        "get_llm",
        lambda: SimpleNamespace(
            invoke=lambda prompt: SimpleNamespace(
                content="Only one generated query."
            )
        ),
    )

    question = "What is RAG?"

    queries = rag.generate_search_queries(question)

    assert queries == [question]


def test_query_generation_fallback_on_model_error(monkeypatch):
    """Model failures must not interrupt the RAG pipeline."""

    def raise_error(prompt):
        raise RuntimeError("Simulated Groq failure")

    monkeypatch.setattr(
        rag,
        "get_llm",
        lambda: SimpleNamespace(invoke=raise_error),
    )

    question = "What is vector search?"

    queries = rag.generate_search_queries(question)

    assert queries == [question]
