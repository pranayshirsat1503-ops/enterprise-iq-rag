from backend.services.llm import get_llm
from langchain_core.messages import SystemMessage, HumanMessage

llm = get_llm()

messages = [
    SystemMessage(
        content="You are EnterpriseIQ, an enterprise AI assistant."
    ),
    HumanMessage(
        content="Explain Retrieval Augmented Generation (RAG) in simple terms."
    )
]

response = llm.invoke(messages)

print("\nEnterpriseIQ Response:\n")
print(response.content)

print("\nModel:", response.response_metadata.get("model_name"))
