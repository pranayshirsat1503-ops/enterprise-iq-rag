from backend.services.document_loader import load_document

file_path = "data/uploads/sample.docx"

documents = load_document(file_path)

print("\nTotal extracted pages:", len(documents))

for document in documents:

    print("\n-----------------------------")

    print("Source:", document.metadata["source"])
    print("Page:", document.metadata["page"])
    print("File Type:", document.metadata["file_type"])

    print("\nExtracted Text:")
    print(document.page_content[:500])
