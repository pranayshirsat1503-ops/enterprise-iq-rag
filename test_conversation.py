
from backend.services.rag import answer_question
from backend.services.chat_memory import clear_chat_history

# Create a new conversation session
session_id = "employee_session_001"

# Clear old history before testing
clear_chat_history(session_id)

# Question 1
question1 = "Where should I save project-related files?"

result1 = answer_question(question1, session_id)

print("\n========== QUESTION 1 ==========")
print(question1)
print("\nEnterpriseIQ:")
print(result1["answer"])


# Question 2 - Follow-up
question2 = "Who should have access to them?"

result2 = answer_question(question2, session_id)

print("\n========== QUESTION 2 ==========")
print(question2)

print("\nRewritten Retrieval Question:")
print(result2["retrieval_query"])

print("\nEnterpriseIQ:")
print(result2["answer"])


# Question 3 - Another follow-up
question3 = "What naming convention should I use?"

result3 = answer_question(question3, session_id)

print("\n========== QUESTION 3 ==========")
print(question3)

print("\nRewritten Retrieval Question:")
print(result3["retrieval_query"])

print("\nEnterpriseIQ:")
print(result3["answer"])
