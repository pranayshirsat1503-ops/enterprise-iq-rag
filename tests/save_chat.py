
from backend.services.chat_memory import add_chat_message

SESSION_ID = "enterpriseiq-persistence-test"

add_chat_message(
    SESSION_ID,
    "What is PostgreSQL?",
    "PostgreSQL is an open-source relational database."
)

print("Test conversation saved successfully!")
print("Session ID:", SESSION_ID)
