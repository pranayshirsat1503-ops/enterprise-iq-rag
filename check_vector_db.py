
from pathlib import Path
import json

# Script is located directly inside EnterpriseIQ
ROOT_DIR = Path(__file__).resolve().parent

print("Project root:", ROOT_DIR)

paths = {
    "FAISS index": ROOT_DIR / "vector_db" / "index.faiss",
    "FAISS metadata": ROOT_DIR / "vector_db" / "index.pkl",
    "Document registry": ROOT_DIR / "data" / "document_registry.json"
}

print("\n========== ENTERPRISEIQ DIAGNOSTICS ==========")

for name, path in paths.items():

    print(f"\n{name}")
    print("Path:", path)

    if path.exists():
        print("Status: EXISTS")
        print("Size:", path.stat().st_size, "bytes")
    else:
        print("Status: MISSING")

registry_path = paths["Document registry"]

if registry_path.exists():

    try:
        with open(registry_path, "r", encoding="utf-8") as file:
            registry = json.load(file)

        print("\nRegistered documents:")

        for document in registry.get("documents", []):
            print(
                document["filename"],
                "|",
                document["file_hash"],
                "|",
                document["total_chunks"]
            )

        print(
            "\nTotal documents:",
            len(registry.get("documents", []))
        )

    except (json.JSONDecodeError, OSError) as error:
        print("\nRegistry read error:", error)

print("\n==============================================")
