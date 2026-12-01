
from pathlib import Path

import pymupdf
from docx import Document as DocxDocument
from langchain_core.documents import Document


def validate_document(file_path: str) -> None:
    """
    Validate the actual structure of PDF and DOCX files.
    Raises ValueError if the file is invalid or unsupported.
    """

    path = Path(file_path)

    if not path.exists() or not path.is_file():
        raise ValueError("Document does not exist.")

    extension = path.suffix.lower()

    # Validate PDF
    if extension == ".pdf":
        try:
            with pymupdf.open(str(path)) as pdf:

                if pdf.is_encrypted:
                    raise ValueError(
                        "Password-protected PDFs are not supported."
                    )

                if pdf.page_count == 0:
                    raise ValueError("PDF contains no pages.")

        except ValueError:
            raise

        except Exception as e:
            raise ValueError(
                "Invalid or corrupted PDF file."
            ) from e

    # Validate DOCX
    elif extension == ".docx":
        try:
            doc = DocxDocument(str(path))
            _ = doc.paragraphs

        except Exception as e:
            raise ValueError(
                "Invalid or corrupted DOCX file."
            ) from e

    else:
        raise ValueError(
            f"Unsupported document format: {extension}"
        )


def load_pdf(file_path: str) -> list[Document]:
    """Extract text from each PDF page."""

    documents = []

    with pymupdf.open(file_path) as pdf:

        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text("text").strip()

            if not text:
                continue

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": Path(file_path).name,
                        "page": page_number,
                        "file_type": "pdf"
                    }
                )
            )

    return documents


def load_docx(file_path: str) -> list[Document]:
    """Extract text from a DOCX document."""

    doc = DocxDocument(file_path)

    text_parts = [
        paragraph.text.strip()
        for paragraph in doc.paragraphs
        if paragraph.text.strip()
    ]

    text = "\n".join(text_parts)

    if not text:
        return []

    return [
        Document(
            page_content=text,
            metadata={
                "source": Path(file_path).name,
                "page": None,
                "file_type": "docx"
            }
        )
    ]


def load_document(file_path: str) -> list[Document]:
    """Validate and load a PDF or DOCX document."""

    validate_document(file_path)

    extension = Path(file_path).suffix.lower()

    if extension == ".pdf":
        return load_pdf(file_path)

    elif extension == ".docx":
        return load_docx(file_path)

    else:
        raise ValueError(
            f"Unsupported document format: {extension}"
        )
