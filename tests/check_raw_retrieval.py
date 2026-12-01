
from backend.services.vector_store import load_vector_store

vector_store = load_vector_store()

questions = [
    "What is processing for inference in generative AI?",
    "How can latency be reduced in production LLM applications?",
    "How are cloud platform costs calculated for generative AI applications?"
]

for question in questions:
    print("\n" + "=" * 70)
    print("QUERY:", question)
    print("=" * 70)

    results = vector_store.similarity_search_with_score(
        question,
        k=5
    )

    for doc, distance in results:
        print("\nPage:", doc.metadata.get("page"))
        print("Distance:", round(float(distance), 4))
        print("Content:")
        print(doc.page_content[:500])
        print("-" * 60)
