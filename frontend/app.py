import uuid
import time
import requests
import streamlit as st

# --------------------------------
# Application configuration
# --------------------------------
API_URL = "http://127.0.0.1:8000"
POLL_INTERVAL_SECONDS = 2
REQUEST_TIMEOUT = 30

st.set_page_config(
    page_title="EnterpriseIQ",
    page_icon="🤖",
    layout="wide",
)

# --------------------------------
# Session state initialization
# --------------------------------
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

if "sessions" not in st.session_state:
    st.session_state.sessions = []

if "selected_session" not in st.session_state:
    st.session_state.selected_session = None

# job_id -> {"session_id": ..., "question": ..., "status": ...}
if "chat_jobs" not in st.session_state:
    st.session_state.chat_jobs = {}

if "job_results" not in st.session_state:
    st.session_state.job_results = {}

# --------------------------------
# API / conversation helpers
# --------------------------------
def load_chat_sessions():
    try:
        response = requests.get(
            f"{API_URL}/chat/sessions",
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        st.session_state.sessions = response.json()
    except requests.RequestException as error:
        st.warning(f"Unable to load conversations: {error}")
        st.session_state.sessions = []


def attach_sources_to_messages(messages, job_results):
    """
    Restore source citations for assistant messages.

    Chat history stores message roles and content. Completed ChatJob results
    store the generated answer together with its retrieved source metadata.
    Match assistant messages to those saved results by their answer text.
    """
    sources_by_answer = {}

    for result in job_results:
        if not isinstance(result, dict):
            continue

        answer = result.get("answer")
        sources = result.get("sources") or []

        if answer and sources:
            sources_by_answer.setdefault(answer, []).append(sources)

    restored_messages = []

    for message in messages:
        role = message.get("role")
        content = message.get("content", "")
        sources = []

        if role == "assistant":
            matching_results = sources_by_answer.get(content, [])
            if matching_results:
                sources = matching_results.pop(0)

        restored_messages.append(
            {
                "role": role,
                "content": content,
                "sources": sources,
            }
        )

    return restored_messages


def load_conversation(session_id):
    try:
        response = requests.get(
            f"{API_URL}/chat/sessions/{session_id}",
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        conversation = response.json()

        st.session_state.session_id = session_id
        st.session_state.selected_session = session_id
        restored_job_results = []

        # Restore this conversation's background jobs so polling continues
        jobs_response = requests.get(
            f"{API_URL}/chat/sessions/{session_id}/jobs",
            timeout=REQUEST_TIMEOUT,
        )
        jobs_response.raise_for_status()

        for job in jobs_response.json():
            job_id = job["job_id"]
            st.session_state.chat_jobs[job_id] = {
                "session_id": session_id,
                "question": job.get("question", ""),
                "status": job.get("status", "pending"),
            }
            if job.get("result"):
                st.session_state.job_results[job_id] = job["result"]
                restored_job_results.append(job["result"])

        # Restore citations using the completed jobs for this conversation.
        st.session_state.messages = attach_sources_to_messages(
            conversation.get("messages", []),
            restored_job_results,
        )

        st.rerun()
    except requests.RequestException as error:
        st.error(f"Unable to load conversation: {error}")


def create_new_chat():
    # Existing jobs are intentionally retained. They continue in the backend.
    st.session_state.session_id = str(uuid.uuid4())
    st.session_state.selected_session = None
    st.session_state.messages = []
    st.rerun()


def delete_conversation(session_id):
    try:
        response = requests.delete(
            f"{API_URL}/chat/{session_id}",
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()

        # Remove only local tracking for jobs belonging to this conversation.
        job_ids = [
            job_id
            for job_id, job in st.session_state.chat_jobs.items()
            if job.get("session_id") == session_id
        ]
        for job_id in job_ids:
            st.session_state.chat_jobs.pop(job_id, None)
            st.session_state.job_results.pop(job_id, None)

        if session_id == st.session_state.session_id:
            st.session_state.session_id = str(uuid.uuid4())
            st.session_state.selected_session = None
            st.session_state.messages = []

        load_chat_sessions()
        st.success("Conversation deleted successfully.")
        st.rerun()
    except requests.RequestException as error:
        st.error(f"Unable to delete conversation: {error}")


def display_sources(sources):
    if not sources:
        return

    with st.expander("📚 View sources"):
        for index, source in enumerate(sources, start=1):
            source_name = (
                source.get("source")
                or source.get("filename")
                or "Unknown"
            )
            st.markdown(f"**Source {index}: {source_name}**")

            page = source.get("page")
            if page is not None:
                st.caption(f"Page: {page}")

            distance = source.get("distance")
            if distance is not None:
                st.caption(f"Retrieval distance: {distance}")

            content = source.get("content")
            if content:
                st.write(content)

            if index < len(sources):
                st.divider()


# --------------------------------
# Background job polling
# --------------------------------
@st.fragment(run_every=f"{POLL_INTERVAL_SECONDS}s")
def poll_background_jobs():
    """Poll submitted jobs without blocking the rest of the Streamlit page."""
    completed_for_active_chat = False

    for job_id, job_info in list(st.session_state.chat_jobs.items()):
        if job_info.get("status") in {"completed", "failed"}:
            continue

        try:
            response = requests.get(
                f"{API_URL}/chat/jobs/{job_id}",
                timeout=10,
            )
            response.raise_for_status()
            job_data = response.json()
        except requests.RequestException:
            # A temporary polling failure should not stop other jobs.
            continue

        status = job_data.get("status", "pending")
        st.session_state.chat_jobs[job_id]["status"] = status

        if status == "completed":
            result = job_data.get("result") or {}
            st.session_state.job_results[job_id] = result

            # RAG persists the user and assistant messages in PostgreSQL.
            # Refresh the visible transcript only if this chat is currently open.
            if job_info.get("session_id") == st.session_state.session_id:
                try:
                    conversation_response = requests.get(
                        f"{API_URL}/chat/sessions/{st.session_state.session_id}",
                        timeout=10,
                    )
                    conversation_response.raise_for_status()
                    conversation = conversation_response.json()
                    active_session_results = [
                        result
                        for result_job_id, result in st.session_state.job_results.items()
                        if st.session_state.chat_jobs.get(
                            result_job_id, {}
                        ).get("session_id") == st.session_state.session_id
                    ]

                    st.session_state.messages = attach_sources_to_messages(
                        conversation.get("messages", []),
                        active_session_results,
                    )
                    completed_for_active_chat = True
                except requests.RequestException:
                    pass

        elif status == "failed":
            st.session_state.job_results[job_id] = {
                "error": job_data.get("error")
                or "Unable to process this question."
            }

    if completed_for_active_chat:
        st.rerun(scope="app")


# --------------------------------
# Application header
# --------------------------------
st.title("🤖 EnterpriseIQ")
st.caption("Enterprise AI Knowledge Assistant")
st.markdown(
    "Ask questions and get answers grounded in your "
    "organization's knowledge base."
)
st.divider()

# Start polling before rendering the chat transcript.
poll_background_jobs()

# --------------------------------
# Sidebar
# --------------------------------
with st.sidebar:
    st.header("💬 Conversations")

    if st.button(
        "➕ New Chat",
        key="new_chat_button",
        use_container_width=True,
    ):
        create_new_chat()

    st.caption("Previous conversations")
    load_chat_sessions()

    sessions = st.session_state.sessions
    if not sessions:
        st.info("No previous conversations.")
    else:
        for session in sessions:
            session_id = session["session_id"]
            title = session.get("title") or "Untitled conversation"
            if len(title) > 30:
                title = title[:30] + "..."

            is_active = session_id == st.session_state.session_id
            col1, col2 = st.columns([5, 1])

            with col1:
                button_label = f"📍 {title}" if is_active else f"💬 {title}"
                if st.button(
                    button_label,
                    key=f"session_{session_id}",
                    use_container_width=True,
                    type="primary" if is_active else "secondary",
                ):
                    if not is_active:
                        load_conversation(session_id)

            with col2:
                if st.button(
                    "🗑️",
                    key=f"delete_session_{session_id}",
                    help="Delete this conversation",
                ):
                    delete_conversation(session_id)

    st.divider()
    st.markdown("### About EnterpriseIQ")
    st.write(
        "EnterpriseIQ uses Retrieval-Augmented Generation (RAG) "
        "to answer questions using indexed documents."
    )
    st.divider()

    # --------------------------------
    # Document upload
    # --------------------------------
    st.header("📁 Document Management")
    uploaded_file = st.file_uploader(
        "Upload company documents",
        type=["pdf", "docx"],
        help="Upload PDF or DOCX files (maximum 10 MB).",
    )

    if st.button(
        "Upload and Index",
        use_container_width=True,
        disabled=uploaded_file is None,
    ):
        try:
            with st.spinner("Processing document..."):
                response = requests.post(
                    f"{API_URL}/documents/upload",
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            uploaded_file.type,
                        )
                    },
                    timeout=300,
                )
                response.raise_for_status()
                result = response.json()

            if result.get("status") == "duplicate":
                st.warning(
                    "This document has already been indexed. "
                    "No new chunks were added."
                )
            elif result.get("status") == "success":
                st.success("Document indexed successfully!")
                st.write(
                    f"**File:** "
                    f"{result.get('filename', uploaded_file.name)}"
                )
                st.write(f"**Sections:** {result.get('total_sections', 0)}")
                st.write(f"**Chunks:** {result.get('total_chunks', 0)}")
                st.info("You can now ask questions about this document.")
            else:
                st.error(
                    result.get("message", "Unexpected upload response.")
                )

        except requests.exceptions.ConnectionError:
            st.error(
                "Cannot connect to EnterpriseIQ API. "
                "Please start the FastAPI server."
            )
        except requests.exceptions.Timeout:
            st.error("Document processing timed out. Please try again.")
        except requests.RequestException as error:
            st.error(f"Document upload failed: {error}")
        except ValueError:
            st.error("Received an invalid response from the API.")

    st.divider()

    # --------------------------------
    # Indexed documents
    # --------------------------------
    st.header("📚 Indexed Documents")
    try:
        response = requests.get(
            f"{API_URL}/documents/",
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        documents_data = response.json()
        documents = documents_data.get("documents", [])

        st.caption(f"Total indexed documents: {len(documents)}")
        if not documents:
            st.info("No documents have been indexed yet.")

        for document in documents:
            with st.expander(f"📄 {document['filename']}"):
                st.write(f"**Sections:** {document['total_sections']}")
                st.write(f"**Chunks:** {document['total_chunks']}")
                st.caption("Document ID (SHA-256)")
                st.code(document["file_hash"], language="text")

                confirm_delete = st.checkbox(
                    "I confirm that I want to delete this document",
                    key=f"confirm_{document['file_hash']}",
                )

                if st.button(
                    "🗑️ Delete Document",
                    key=f"delete_{document['file_hash']}",
                    disabled=not confirm_delete,
                    use_container_width=True,
                ):
                    try:
                        delete_response = requests.delete(
                            f"{API_URL}/documents/{document['file_hash']}",
                            timeout=60,
                        )
                        delete_response.raise_for_status()
                        st.success(
                            f"{document['filename']} deleted successfully!"
                        )
                        st.rerun()
                    except requests.RequestException as error:
                        st.error(f"Deletion failed: {error}")

    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to EnterpriseIQ API.")
    except requests.RequestException as error:
        st.error(f"Unable to load indexed documents: {error}")
    except ValueError:
        st.error("Invalid document list response from API.")

# --------------------------------
# Display conversation messages
# --------------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            display_sources(message.get("sources", []))

# Show the status of jobs belonging to the currently selected chat.
active_jobs = [
    (job_id, job)
    for job_id, job in st.session_state.chat_jobs.items()
    if job.get("session_id") == st.session_state.session_id
    and job.get("status") in {"pending", "processing"}
]
for job_id, job in active_jobs:
    st.info(
        f"⏳ Working on: {job.get('question', 'Your question')} "
        f"({job.get('status', 'pending')})"
    )

# --------------------------------
# Chat input and asynchronous submit
# --------------------------------
question = st.chat_input(
    "Ask something about your company documents..."
)

if question:
    submitted_session_id = st.session_state.session_id

    # Show the user's message immediately. The backend stores the final
    # conversation transcript when the RAG job finishes.
    st.session_state.messages.append(
        {"role": "user", "content": question, "sources": []}
    )

    try:
        response = requests.post(
            f"{API_URL}/chat/submit",
            json={
                "question": question,
                "session_id": submitted_session_id,
            },
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        job_data = response.json()

        job_id = job_data["job_id"]
        st.session_state.chat_jobs[job_id] = {
            "session_id": submitted_session_id,
            "question": question,
            "status": job_data.get("status", "pending"),
        }

        st.rerun()

    except requests.exceptions.ConnectionError:
        error_message = (
            "Cannot connect to the EnterpriseIQ API. "
            "Please make sure the FastAPI server is running."
        )
        st.session_state.messages.append(
            {"role": "assistant", "content": error_message, "sources": []}
        )
        st.error(error_message)

    except requests.exceptions.Timeout:
        error_message = "The request timed out while submitting the question."
        st.session_state.messages.append(
            {"role": "assistant", "content": error_message, "sources": []}
        )
        st.error(error_message)

    except requests.RequestException as error:
        error_message = f"Unable to submit your question: {error}"
        st.session_state.messages.append(
            {"role": "assistant", "content": error_message, "sources": []}
        )
        st.error(error_message)

    except (KeyError, ValueError):
        error_message = "Received an unexpected response from the API."
        st.session_state.messages.append(
            {"role": "assistant", "content": error_message, "sources": []}
        )
        st.error(error_message)
