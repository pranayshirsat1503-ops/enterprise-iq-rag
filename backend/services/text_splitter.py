
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


def split_documents(
    documents: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[Document]:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks = splitter.split_documents(documents)

    # Assign a sequential index within each original document/page.
    chunk_counters = {}

    for chunk in chunks:
        key = (
            chunk.metadata.get("document_id"),
            chunk.metadata.get("source"),
            chunk.metadata.get("page"),
        )

        chunk_index = chunk_counters.get(key, 0)
        chunk.metadata["chunk_index"] = chunk_index

        chunk_counters[key] = chunk_index + 1

    return chunks
