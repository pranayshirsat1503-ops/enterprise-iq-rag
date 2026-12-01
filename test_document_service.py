from backend.services.document_service import ingest_document

file_path = "data/uploads/sample.docx"

result = ingest_document(file_path)

print("\nIngestion Result:")
print(result)