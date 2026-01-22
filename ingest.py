#!/usr/bin/env python3
import os
from pathlib import Path

from src.ingestion.document_loader import DocumentIngestion
from src.rag.retriever import find_documents


def main():
    data_dir = Path("data")
    if not data_dir.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        print("📁 Created ./data folder. Put your PDFs in there and re-run: python ingest.py")
        return

    # Collect PDFs
    pdf_paths = sorted([str(p) for p in data_dir.glob("**/*.pdf")])
    if not pdf_paths:
        print("⚠️  No PDFs found in ./data")
        print("➡️  Put at least one .pdf inside ./data and re-run: python ingest.py")
        return

    # Initialize ingestion (DocumentIngestion will drop dir if RESET_PIXELS=1 is set)
    ingestion = DocumentIngestion(dir_name="context_engineering")

    # Ensure embedding index exists (name: e5)
    ingestion.add_embedding_index()

    # Ingest documents
    print(f"📄 Ingesting {len(pdf_paths)} PDF(s) from ./data ...")
    ingestion.ingest_documents(pdf_paths)

    # Smoke test retrieval
    print("\n🧪 Smoke test: searching for something generic...")
    results = find_documents("summary", top_k=3, idx_name="e5")

    if not results:
        print("⚠️  Smoke test returned no results.")
        print("This can happen if:")
        print("  - the PDF has little/no extractable text")
        print("  - chunking/indexing did not run correctly")
        print("Try a more specific query you expect in the PDF, or test with a text-heavy PDF.")
    else:
        print("✅ Smoke test OK. Top results:")
        for i, r in enumerate(results, 1):
            snippet = (r.get("text") or "").replace("\n", " ").strip()
            if len(snippet) > 200:
                snippet = snippet[:200] + "..."
            print(f"{i}. score={r.get('similarity'):.4f}  {snippet}")

    print("\n✅ Done.")
    print("Next: run your demo chat with: python main.py")


if __name__ == "__main__":
    main()

