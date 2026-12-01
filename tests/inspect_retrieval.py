
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from backend.services.vector_store import load_vector_store

QUESTIONS = [
    "What is Generative AI?",
    "What are the applications of GenAI?",
    "What are the phases of an LLM application lifecycle?"
]

TOP_K = 5


def inspect():
    vector_store = load_vector_store()

    for question in QUESTIONS:
        print("\n" + "=" * 80)
        print("QUESTION:", question)
        print("=" * 80)

        results = vector_store.similarity_search_with_score(
            question,
            k=TOP_K
        )

        for index, (doc, score) in enumerate(results, start=1):
            print(f"\n--- Result {index} ---")
            print("Source:", doc.metadata.get("source"))
            print("Page:", doc.metadata.get("page"))
            print("Distance:", round(float(score), 4))
            print("Content:")
            print(doc.page_content[:1200])
            print("-" * 60)


if __name__ == "__main__":
    inspect()
