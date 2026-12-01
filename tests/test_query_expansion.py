
import pytest

from backend.services import llm as llm_service
from backend.services import vector_store as vector_store_service


def expand_query(question):
    """Expand a question into a semantic search query."""

    llm = llm_service.get_llm()

    prompt = f"""
You are a query expansion assistant for a document RAG system.

Rewrite the user's question into a natural-language semantic
search query.

Instructions:
1. Identify the main topic and intent.
2. Include synonyms and closely related concepts.
3. Include likely terminology used in technical documents.
4. Preserve the original meaning.
5. Do not use Boolean operators such as AND or OR.
6. Do not include filetype filters.
7. Do not answer the question.
8. Do not invent specific facts.

Return only one concise natural-language search query.

User question:
{question}
"""

    response = llm.invoke(prompt)

    return response.content.strip()


class FakeResponse:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    def invoke(self, prompt):
        assert "User question:" in prompt

        return FakeResponse(
            "Generative AI applications, capabilities, "
            "and large language model use cases"
        )


class FakeVectorStore:
    def __init__(self):
        self.received_query = None
        self.received_k = None

    def similarity_search_with_score(self, query, k=5):
        self.received_query = query
        self.received_k = k

        return []


@pytest.fixture
def vector_store():
    return FakeVectorStore()


@pytest.fixture
def mock_llm(monkeypatch):
    monkeypatch.setattr(
        llm_service,
        "get_llm",
        lambda: FakeLLM()
    )


@pytest.mark.parametrize(
    "question",
    [
        "What is Generative AI?",
        "What are the applications of GenAI?",
        "What are the phases of an LLM application lifecycle?"
    ]
)
def test_retrieval(question, vector_store, mock_llm):
    expanded_query = expand_query(question)

    results = vector_store.similarity_search_with_score(
        expanded_query,
        k=5
    )

    assert expanded_query
    assert vector_store.received_query == expanded_query
    assert vector_store.received_k == 5
    assert results == []


def test_load_vector_store_function_available():
    assert callable(vector_store_service.load_vector_store)
