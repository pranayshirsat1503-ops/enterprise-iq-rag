
from backend.services.chat_memory import (
    get_chat_history,
    clear_chat_history,
)

SESSION_ID = "enterpriseiq-persistence-test"

try:
    history = get_chat_history(SESSION_ID)

    print("\nRetrieved conversation:")

    for message in history:
        print(type(message).__name__, ":", message.content)

    assert len(history) == 2
    assert history[0].content == "What is PostgreSQL?"
    assert history[1].content == (
        "PostgreSQL is an open-source relational database."
    )

    print("\nPersistence verification successful!")

finally:
    clear_chat_history(SESSION_ID)
    print("Test session cleaned up.")
