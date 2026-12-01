
from backend.services.rag import answer_question

question = "Where should I save project-related files?"
result = answer_question(question)

print("\n========== ENTERPRISEIQ ==========")

print("\nQuestion:")
print(question)

print("\nAI Answer:")
print(result["answer"])

print("\nRetrieved Sources:")

for i, source in enumerate(result["sources"], start=1):
    print("\n-----------------------------")
    print("Result:", i)
    print("Document:", source["source"])
    print("Page:", source["page"])
    print("FAISS Distance:", source["distance"])
    print("Content:", source["content"][:250])
