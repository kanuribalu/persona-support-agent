# =============================================================================
# FILE: src/rag_pipeline.py
# PURPOSE: Builds and queries the RAG (Retrieval-Augmented Generation) system.
#
# WHY NOT CHROMADB?
#   ChromaDB pulls in opentelemetry + protobuf + grpc packages that frequently
#   conflict with the protobuf version Streamlit Cloud uses, causing crashes
#   like "TypeError: Descriptors cannot be created directly" or
#   "Metaclasses with custom tp_new are not supported".
#   This lightweight implementation stores vectors in a plain JSON file and
#   does similarity search with numpy — same RAG behavior, zero fragile deps.
#
# FLOW:
#   Document Text
#       → Split into chunks (400 chars each)
#       → Convert each chunk to embedding vector
#       → Store in a local JSON file (acts as our vector database)
#
#   User Query
#       → Convert to embedding vector
#       → Compute cosine similarity against all stored vectors using numpy
#       → Return top-3 most similar chunks
# =============================================================================

import os
import json
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from google import genai
from src.config import (
    GEMINI_API_KEY, EMBEDDING_MODEL, CHROMA_DB_DIR,
    CHUNK_SIZE, CHUNK_OVERLAP, TOP_K
)

STORE_FILE = os.path.join(CHROMA_DB_DIR, "vector_store.json")


class LocalRAGPipeline:
    """
    Manages document ingestion (storing) and context retrieval (searching).
    Stores embeddings in a local JSON file and searches them using numpy
    cosine similarity — a lightweight drop-in replacement for ChromaDB.
    """

    def __init__(self):
        self.client = genai.Client(api_key=GEMINI_API_KEY)
        os.makedirs(CHROMA_DB_DIR, exist_ok=True)
        self.store = self._load_store()
        print(f"[RAG] Local vector store ready at '{STORE_FILE}'.")
        print(f"[RAG] Current document chunks in DB: {len(self.store)}")

    def _load_store(self) -> list:
        if os.path.exists(STORE_FILE):
            with open(STORE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        return []

    def _save_store(self):
        with open(STORE_FILE, "w", encoding="utf-8") as f:
            json.dump(self.store, f)

    def get_embedding(self, text: str) -> list:
        """Converts a text string into an embedding vector using Gemini."""
        response = self.client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=text
        )
        return response.embeddings[0].values

    def ingest_document(self, doc_name: str, content: str):
        """Splits a document into chunks and stores them with their embeddings."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )
        chunks = splitter.split_text(content)
        print(f"[RAG] Ingesting '{doc_name}': {len(chunks)} chunks created.")

        existing_ids = {item["id"] for item in self.store}

        for idx, chunk in enumerate(chunks):
            chunk_id = f"{doc_name}_chunk_{idx}"
            if chunk_id in existing_ids:
                continue

            embedding = self.get_embedding(chunk)
            self.store.append({
                "id": chunk_id,
                "text": chunk,
                "source": doc_name,
                "chunk_index": idx,
                "embedding": embedding
            })

        self._save_store()
        print(f"[RAG] '{doc_name}' ingestion complete.")

    def retrieve_context(self, query: str, top_k: int = TOP_K) -> list:
        """Finds the most relevant document chunks using cosine similarity."""
        if not self.store:
            return []

        query_vector = np.array(self.get_embedding(query))
        all_vectors = np.array([item["embedding"] for item in self.store])

        query_norm = np.linalg.norm(query_vector)
        doc_norms = np.linalg.norm(all_vectors, axis=1)

        denom = (doc_norms * query_norm)
        denom[denom == 0] = 1e-10

        similarities = (all_vectors @ query_vector) / denom

        k = min(top_k, len(self.store))
        top_indices = np.argsort(similarities)[::-1][:k]

        retrieved_items = []
        for i in top_indices:
            retrieved_items.append({
                "text": self.store[i]["text"],
                "source": self.store[i]["source"],
                "score": round(float(similarities[i]), 4)
            })

        return retrieved_items

    def get_document_count(self) -> int:
        return len(self.store)


if __name__ == "__main__":
    pipeline = LocalRAGPipeline()

    sample_doc = """
    API Authentication Guide

    To authenticate with our API, include your Bearer token in the Authorization header.
    Example: Authorization: Bearer YOUR_API_KEY

    Common errors:
    - 401 Unauthorized: Your API key is missing or invalid. Regenerate it from the dashboard.
    - 403 Forbidden: Your key exists but lacks permission for this endpoint.
    - 429 Too Many Requests: You have exceeded the rate limit of 100 requests/minute.
    """

    pipeline.ingest_document("test_api_doc", sample_doc)

    query = "Why am I getting a 401 error?"
    results = pipeline.retrieve_context(query)

    print(f"\nQuery: {query}")
    for r in results:
        print(f"\n  Source : {r['source']}")
        print(f"  Score  : {r['score']}")
        print(f"  Text   : {r['text'][:100]}...")
