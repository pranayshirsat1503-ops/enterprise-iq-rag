
from uuid import uuid4

import pytest

from backend.services.chat_memory import (
    add_chat_message,
    get_chat_history,
    clear_chat_history,
)


@pytest.mark.integration
def test_chat_memory_persistence():
    session_id = str(uuid4())

    question = "What is RAG?"
    answer = "RAG stands for Retrieval-Augmented Generation."

    try:
        # 1. Save the conversation to PostgreSQL
        add_chat_message(session_id, question, answer)

        # 2. Retrieve history using a separate database session
        history = get_chat_history(session_id)

        print("\nRetrieved conversation:")
        for message in history:
            print(type(message).__name__, ":", message.content)

        # 3. Verify both messages
        assert len(history) == 2
        assert history[0].content == question
        assert history[1].content == answer

        # 4. Retrieve again to verify persistence
        second_history = get_chat_history(session_id)

        assert len(second_history) == 2
        assert second_history[0].content == question
        assert second_history[1].content == answer

        print("\nChat persistence verified successfully!")

    finally:
        # 5. Clean up test data
        clear_chat_history(session_id)

    # 6. Verify deletion
    history_after_clear = get_chat_history(session_id)

    assert len(history_after_clear) == 0

    print("\nChat memory test passed!")
