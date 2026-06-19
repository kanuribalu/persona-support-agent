# =============================================================================
# FILE: src/rag_pipeline.py
# PURPOSE: Builds and queries the RAG (Retrieval-Augmented Generation) system.
#
# WHAT IS RAG?
#   Instead of letting the AI make up answers, we:
#   1. Store real support documents in a vector database
#   2. When user asks something, find the most relevant document chunks
#   3. Feed those chunks to the AI so it answers from REAL facts only
#
# FLOW:
#   Document Text
#       → Split into chunks (400 chars each)
#       → Convert each chunk to embedding vector (768 numbers)
#       → Store in ChromaDB
#
#   User Query
#       → Convert to embedding vector
#       → Find top-3 most similar chunks via cosine similarity
#       → Return those chunks to the generator
# =============================================================================

import os

# Disable ChromaDB's anonymous telemetry BEFORE importing chromadb.
# This prevents chromadb from loading its opentelemetry/protobuf telemetry
# module, which conflicts with the protobuf version Streamlit Cloud uses
# and causes a "TypeError: Descriptors cannot be created directly" crash.
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY_IMPL"] = "none"

from langchain_text_splitters import RecursiveCharacterTextSplitter
from google import genai
import chromadb
from chromadb.config import Settings
from src.config import (
    GEMINI_API_KEY, EMBEDDING_MODEL, CHROMA_DB_DIR,
    CHROMA_COLLECTION_NAME, CHUNK_SIZE, CHUNK_OVERLAP, TOP_K
)


class LocalRAGPipeline:
    """
    Manages document ingestion (storing) and context retrieval (searching).
    Uses ChromaDB as local vector store and Gemini for generating embeddings.
    """

    def __init__(self):
        """
        Initialize connections to Gemini API and ChromaDB.
        ChromaDB is persistent — data survives between app restarts.
        """
        # Gemini client for generating embeddings
        self.client = genai.Client(api_key=GEMINI_API_KEY)

        # ChromaDB client — saves data to ./chroma_db folder on disk
        # anonymized_telemetry=False stops chromadb from trying to load its
        # opentelemetry exporter, which is what crashes on Streamlit Cloud.
        self.chroma_client = chromadb.PersistentClient(
            path=CHROMA_DB_DIR,
            settings=Settings(anonymized_telemetry=False)
        )

        # Create or load existing collection (like a database table)
        self.collection = self.chroma_client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}  # Use cosine distance for similarity
        )

        print(f"[RAG] ChromaDB collection '{CHROMA_COLLECTION_NAME}' ready.")
        print(f"[RAG] Current document chunks in DB: {self.collection.count()}")

    # -------------------------------------------------------------------------
    # STEP 1: Generate Embedding
    # -------------------------------------------------------------------------
    def get_embedding(self, text: str) -> list:
        """
        Converts a text string into a 768-dimensional embedding vector.

        WHY EMBEDDINGS?
        Computers don't understand language, but they understand numbers.
        An embedding maps meaning to math — similar texts get similar vectors.

        Example:
            "How do I reset password?" and "Where is the password change page?"
            → both produce vectors that are mathematically close to each other
            → even though they share almost no identical words

        Args:
            text (str): Any text string to embed

        Returns:
            list: A list of 768 float numbers representing the text's meaning
        """
        response = self.client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=text
        )
        return response.embeddings[0].values

    # -------------------------------------------------------------------------
    # STEP 2: Ingest Document into Vector DB
    # -------------------------------------------------------------------------
    def ingest_document(self, doc_name: str, content: str):
        """
        Splits a document into chunks and stores them in ChromaDB with embeddings.

        WHY CHUNK?
        - LLMs have context window limits (can't read 50 pages at once)
        - Smaller chunks = more focused and accurate retrieval
        - chunk_overlap prevents important info from being cut at boundaries

        Args:
            doc_name (str): Identifier for this document (e.g., "api_troubleshooting")
            content  (str): The full text of the document
        """
        # RecursiveCharacterTextSplitter tries to split on:
        # paragraphs (\n\n) → sentences (\n) → words ( ) → characters
        # This keeps natural text boundaries intact
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,       # Max 400 characters per chunk
            chunk_overlap=CHUNK_OVERLAP  # 40 chars shared between adjacent chunks
        )
        chunks = splitter.split_text(content)

        print(f"[RAG] Ingesting '{doc_name}': {len(chunks)} chunks created.")

        for idx, chunk in enumerate(chunks):
            # Generate a unique ID for this chunk
            chunk_id = f"{doc_name}_chunk_{idx}"

            # Check if this chunk already exists in DB (avoid duplicates on reload)
            existing = self.collection.get(ids=[chunk_id])
            if existing and existing["ids"]:
                continue  # Skip if already indexed

            # Convert chunk text to embedding vector
            embedding = self.get_embedding(chunk)

            # Store in ChromaDB: ID + embedding + original text + metadata
            self.collection.add(
                ids=[chunk_id],
                embeddings=[embedding],
                documents=[chunk],
                metadatas=[{
                    "source": doc_name,
                    "chunk_index": idx
                }]
            )

        print(f"[RAG] '{doc_name}' ingestion complete.")

    # -------------------------------------------------------------------------
    # STEP 3: Retrieve Relevant Context for a Query
    # -------------------------------------------------------------------------
    def retrieve_context(self, query: str, top_k: int = TOP_K) -> list:
        """
        Finds the most relevant document chunks for the user's query.

        HOW IT WORKS (Cosine Similarity):
            similarity(Q, D) = (Q · D) / (||Q|| × ||D||)

            - Q = query embedding vector
            - D = each stored document chunk vector
            - Result ranges from 0.0 (unrelated) to 1.0 (identical meaning)
            - Returns top-k chunks with highest scores

        Args:
            query (str): The user's support question
            top_k (int): Number of top chunks to retrieve (default: 3)

        Returns:
            list of dicts: [
                {
                    "text": "chunk content...",
                    "source": "api_troubleshooting",
                    "score": 0.87
                },
                ...
            ]
        """
        # Convert the user's query into an embedding vector
        query_vector = self.get_embedding(query)

        # Query ChromaDB — it calculates distance to all stored vectors
        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=min(top_k, self.collection.count())  # Avoid error if DB has fewer chunks
        )

        # Format results into clean dictionaries
        retrieved_items = []
        if results and results["documents"] and results["documents"][0]:
            for i in range(len(results["documents"][0])):
                # ChromaDB returns distance (0=identical, 2=opposite)
                # We convert to similarity score: score = 1 - distance
                distance = results["distances"][0][i] if results.get("distances") else 0.0
                score = max(0.0, 1.0 - distance)  # Clamp to minimum 0.0

                retrieved_items.append({
                    "text": results["documents"][0][i],
                    "source": results["metadatas"][0][i]["source"],
                    "score": round(score, 4)
                })

        return retrieved_items

    def get_document_count(self) -> int:
        """Returns total number of chunks currently stored in ChromaDB."""
        return self.collection.count()


# =============================================================================
# QUICK TEST — run: python src/rag_pipeline.py
# =============================================================================
if __name__ == "__main__":
    pipeline = LocalRAGPipeline()

    # Test with a small sample document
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

    # Test retrieval
    query = "Why am I getting a 401 error?"
    results = pipeline.retrieve_context(query)

    print(f"\nQuery: {query}")
    for r in results:
        print(f"\n  Source : {r['source']}")
        print(f"  Score  : {r['score']}")
        print(f"  Text   : {r['text'][:100]}...")
