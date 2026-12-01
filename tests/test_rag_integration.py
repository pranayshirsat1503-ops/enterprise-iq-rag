
import uuid
import re
import pytest

from backend.services.llm import get_llm
from backend.services.rag import answer_question


@pytest.mark.integration
def test_groq_connection():
    """Verify that Groq returns a non-empty response."""

    llm = get_llm()

    response = llm.invoke(
        "Explain what inference means in generative AI in three sentences."
    )

    assert response is not None
    assert response.content is not None
    assert isinstance(response.content, str)
    assert response.content.strip() != ""

    print("\nGroq connection successful.")
    print("Response:", response.content)



@pytest.mark.integration
def test_rag_pipeline():
    """Test retrieval, grounded answer generation and citation coverage."""

    question = (
        "How can a cloud data platform help manage "
        "generative AI infrastructure costs?"
    )

    session_id = str(uuid.uuid4())

    result = answer_question(
        question=question,
        session_id=session_id,
    )

    # 1. Validate response structure
    assert isinstance(result, dict)
    assert "answer" in result
    assert "sources" in result
    assert "retrieval_query" in result
    assert "answerability" in result

    answer = result["answer"]
    sources = result["sources"]
    answerability = result["answerability"]

    assert isinstance(answer, str)
    assert answer.strip() != ""
    assert isinstance(sources, list)
    assert len(sources) > 0

    # 2. Validate source metadata
    for source in sources:
        assert isinstance(source, dict)
        assert source.get("source")
        assert source.get("page") is not None

    # 3. Validate retrieval coverage
    source_pages = {
        str(source.get("page"))
        for source in sources
        if source.get("source")
        and "Generative-AI-and-LLMs-for-Dummies" in source.get("source", "")
    }

    assert "16" in source_pages, (
        "Expected cloud data platform infrastructure evidence "
        "from PDF page 16."
    )

    assert "39" in source_pages, (
        "Expected cloud infrastructure cost-management evidence "
        "from PDF page 39."
    )

    # 4. Require a verified answer
    assert answerability == "SUFFICIENT", (
        f"Expected SUFFICIENT, received {answerability}. "
        "The generated answer must pass claim verification."
    )

    # 5. Check that the answer covers cost-management concepts
    normalized_answer = answer.lower()

    # Normalize Unicode hyphens and dash characters.
    normalized_answer = re.sub(
        r"[\u2010-\u2015\u2212]",
        "-",
        normalized_answer
    )

    assert "per-second" in normalized_answer or "per second" in normalized_answer, (
        "Expected the answer to explain per-second billing."
    )

    assert (
        "guardrail" in normalized_answer
        or "monitoring" in normalized_answer
        or "usage-based" in normalized_answer
    ), "Expected a documented cost-management control."

    print("\nRAG pipeline validation successful.")
    print("\nAnswer:", answer)
    print("\nAnswerability:", answerability)
    print("\nRetrieval query:", result["retrieval_query"])
    print("\nRetrieved pages:", sorted(source_pages))
    print("\nNumber of sources:", len(sources))




@pytest.mark.integration
def test_rag_known_answer():
    question = (
        "What is the annual leave entitlement, "
        "and how many days can employees carry forward?"
    )

    session_id = str(uuid.uuid4())

    result = answer_question(
        question=question,
        session_id=session_id
    )

    answer = result["answer"]
    sources = result["sources"]

    print("\nKnown-answer RAG test")
    print("Answer:", answer)
    print("Sources:", sources)

    # Verify the expected policy information
    assert "18" in answer, "Annual leave entitlement should be 18 days."
    assert "5" in answer, "Carry-forward limit should be 5 days."

    # Verify source attribution
    assert len(sources) > 0, "At least one source should be returned."

    assert any(
        "HR_Leave_Policy" in source.get("source", "")
        or "HR Leave Policy" in source.get("source", "")
        for source in sources
    ), "Expected HR leave policy source was not found."


@pytest.mark.integration
def test_rag_unsupported_question():
    question = (
        "What is the company's annual performance bonus "
        "percentage for employees?"
    )

    session_id = str(uuid.uuid4())

    result = answer_question(
        question=question,
        session_id=session_id
    )

    answer = result["answer"]
    answerability = result["answerability"]

    print("\nUnsupported-question test")
    print("Answer:", answer)
    print("Answerability:", answerability)

    assert isinstance(answer, str)
    assert answer.strip() != ""

    # The system should not invent an unsupported bonus percentage.
    assert answerability != "ANSWERED", (
        "The system should not confidently answer a question "
        "that is unsupported by the indexed documents."
    )
