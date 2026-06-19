# =============================================================================
# FILE: ingest_all.py
# PURPOSE: One-time script to load all documents from /data into ChromaDB.
#
# RUN THIS ONCE before starting the app:
#   python ingest_all.py
#
# After running, ChromaDB saves everything in ./chroma_db folder.
# You do NOT need to run this again unless you add new documents.
# =============================================================================

import os
from pypdf import PdfReader
from src.rag_pipeline import LocalRAGPipeline
from src.config import DATA_DIR


def load_text_file(filepath: str) -> str:
    """Read a plain .txt or .md file and return its content as a string."""
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()


def load_pdf_file(filepath: str) -> str:
    """
    Read a PDF file page by page and return all text combined.
    pypdf handles the complex PDF format and extracts readable text.
    """
    reader = PdfReader(filepath)
    all_text = ""
    for page_num, page in enumerate(reader.pages):
        page_text = page.extract_text()
        if page_text:  # Some pages may be image-only and return None
            all_text += f"\n--- Page {page_num + 1} ---\n{page_text}"
    return all_text


def ingest_all_documents():
    """
    Scans the /data folder and ingests all supported files into ChromaDB.
    Supported formats: .txt, .md, .pdf
    """
    print("=" * 60)
    print("  DOCUMENT INGESTION SCRIPT")
    print("=" * 60)

    # Initialize the RAG pipeline (connects to ChromaDB)
    pipeline = LocalRAGPipeline()

    # Check if data directory exists
    if not os.path.exists(DATA_DIR):
        print(f"ERROR: Data directory '{DATA_DIR}' not found!")
        print("Create the /data folder and add your documents first.")
        return

    # Get all files in the data directory
    files = os.listdir(DATA_DIR)
    supported_files = [f for f in files if f.endswith((".txt", ".md", ".pdf"))]

    if not supported_files:
        print(f"No supported files found in {DATA_DIR}/")
        print("Add .txt, .md, or .pdf files and run again.")
        return

    print(f"\nFound {len(supported_files)} document(s) to process:\n")

    success_count = 0
    error_count = 0

    for filename in supported_files:
        filepath = os.path.join(DATA_DIR, filename)
        doc_name = os.path.splitext(filename)[0]  # Remove extension for the ID

        print(f"  Processing: {filename}")

        try:
            # Choose the right reader based on file extension
            if filename.endswith(".pdf"):
                content = load_pdf_file(filepath)
                print(f"    → PDF loaded ({len(content)} chars)")
            else:
                content = load_text_file(filepath)
                print(f"    → Text loaded ({len(content)} chars)")

            # Ingest into ChromaDB (splits into chunks + embeds + stores)
            pipeline.ingest_document(doc_name, content)
            print(f"    ✓ Ingested successfully\n")
            success_count += 1

        except Exception as e:
            print(f"    ✗ ERROR ingesting {filename}: {e}\n")
            error_count += 1

    print("=" * 60)
    print(f"  INGESTION COMPLETE")
    print(f"  Successful : {success_count} file(s)")
    print(f"  Errors     : {error_count} file(s)")
    print(f"  Total chunks in DB: {pipeline.get_document_count()}")
    print("=" * 60)
    print("\nYou can now run the app: streamlit run app.py")


if __name__ == "__main__":
    ingest_all_documents()
