from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException
from backend.services.document_service import ingest_document
from backend.services.document_service import get_all_documents
from backend.services.document_service import delete_document
router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)

ROOT_DIR = Path(__file__).resolve().parents[2]
UPLOAD_DIR = ROOT_DIR / "data" / "uploads"

ALLOWED_EXTENSIONS = {".pdf", ".docx"}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB



@router.post("/upload")
def upload_document(file: UploadFile = File(...)):
    extension = Path(file.filename or "").suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and DOCX files are supported."
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    import uuid
    safe_filename = f"{uuid.uuid4().hex}{extension}"
    file_path = UPLOAD_DIR / safe_filename

    try:
        total_size = 0

        with file_path.open("wb") as buffer:
            while True:
                chunk = file.file.read(1024 * 1024)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File size cannot exceed 10 MB."
                    )

                buffer.write(chunk)

        result = ingest_document(
            str(file_path),
            original_filename=file.filename
        )

        if result["status"] == "duplicate":
            file_path.unlink(missing_ok=True)

            return {
                "message": "This document has already been indexed.",
                "original_filename": file.filename,
                **result
            }

        return {
            "message": "Document uploaded and indexed successfully.",
            "original_filename": file.filename,
            **result
        }

    except HTTPException:
        raise

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        ) 

    except Exception as e:
        import traceback

        print("\n========== DOCUMENT UPLOAD ERROR ==========")
        print("Error:", repr(e))
        traceback.print_exc()
        print("============================================\n")

        raise HTTPException(
            status_code=500,
            detail="Document upload or indexing failed."
        )

    finally:
        # Remove temporary/failed uploads that weren't registered.
        # Successfully indexed files are retained.
        if file_path.exists():
            try:
                from backend.services.document_service import load_registry

                registry = load_registry()
                registered = any(
                    doc.get("stored_filename") == file_path.name
                    for doc in registry["documents"]
                )

                if not registered:
                    file_path.unlink(missing_ok=True)

            except Exception:
                # Avoid hiding the original upload error.
                pass

        file.file.close()


@router.get("/")
def list_documents():
    """List all indexed documents."""

    try:
        return get_all_documents()

    except Exception as e:
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve documents."
        )


@router.delete("/{document_id}")
def remove_document(document_id: str):
    try:
        return delete_document(document_id)

    except ValueError as e:
        raise HTTPException(
            status_code=404,
            detail=str(e)
        )

    except Exception:
        import traceback
        traceback.print_exc()

        raise HTTPException(
            status_code=500,
            detail="Unable to delete document."
        )
