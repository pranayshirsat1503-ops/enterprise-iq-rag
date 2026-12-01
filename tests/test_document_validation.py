
import pytest
import pymupdf
from docx import Document as DocxDocument

from backend.services.document_loader import validate_document


def create_valid_pdf(file_path):
    """Create a valid one-page PDF for testing."""
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "EnterpriseIQ test document")
    pdf.save(str(file_path))
    pdf.close()


def create_valid_docx(file_path):
    """Create a valid DOCX document for testing."""
    doc = DocxDocument()
    doc.add_paragraph("EnterpriseIQ test document")
    doc.save(str(file_path))


def test_valid_pdf(tmp_path):
    file_path = tmp_path / "valid.pdf"
    create_valid_pdf(file_path)

    validate_document(str(file_path))


def test_valid_docx(tmp_path):
    file_path = tmp_path / "valid.docx"
    create_valid_docx(file_path)

    validate_document(str(file_path))


def test_nonexistent_document():
    with pytest.raises(ValueError, match="Document does not exist"):
        validate_document("nonexistent.pdf")


def test_unsupported_document_format(tmp_path):
    file_path = tmp_path / "document.txt"
    file_path.write_text("Test document")

    with pytest.raises(ValueError, match="Unsupported document format"):
        validate_document(str(file_path))


def test_corrupted_pdf(tmp_path):
    file_path = tmp_path / "corrupted.pdf"
    file_path.write_text("This is not a valid PDF")

    with pytest.raises(ValueError, match="Invalid or corrupted PDF"):
        validate_document(str(file_path))


def test_corrupted_docx(tmp_path):
    file_path = tmp_path / "corrupted.docx"
    file_path.write_text("This is not a valid DOCX")

    with pytest.raises(ValueError, match="Invalid or corrupted DOCX"):
        validate_document(str(file_path))



def test_empty_pdf(tmp_path):
    file_path = tmp_path / "empty.pdf"

    pdf = pymupdf.open()
    pdf.new_page()
    pdf.delete_page(0)
    
    # Save a valid PDF containing zero pages using a temporary
    # one-page PDF as the source.
    temporary_pdf = tmp_path / "temporary.pdf"

    temp_doc = pymupdf.open()
    temp_doc.new_page()
    temp_doc.save(str(temporary_pdf))
    temp_doc.close()

    with pymupdf.open(str(temporary_pdf)) as source:
        empty_pdf = pymupdf.open()
        empty_pdf.insert_pdf(source)
        empty_pdf.delete_page(0)

        # PyMuPDF cannot save a zero-page PDF, so create the
        # zero-page PDF structure through a new empty document
        # is not supported directly.
        empty_pdf.close()

    pdf.close()

    # A PDF header without a valid document structure is corrupted,
    # so this test is not suitable for testing the zero-page condition.
    # Test the validation branch directly instead.
    class EmptyPDF:
        is_encrypted = False
        page_count = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    import backend.services.document_loader as loader

    original_open = loader.pymupdf.open

    try:
        loader.pymupdf.open = lambda *args, **kwargs: EmptyPDF()

        with pytest.raises(ValueError, match="PDF contains no pages"):
            validate_document(str(temporary_pdf))
    finally:
        loader.pymupdf.open = original_open
