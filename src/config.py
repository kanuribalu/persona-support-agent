# =============================================================================
# FILE: src/config.py
# PURPOSE: Central configuration file for the entire project.
#          All settings live here so you only need to change one file.
# =============================================================================

import os
from dotenv import load_dotenv

# Load the .env file so GEMINI_API_KEY becomes available via os.environ
load_dotenv()

# --- API Key ---
# Reads the key from your .env file. Never hardcode the key directly in code.
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

# --- Gemini Model Names ---
# Model used for chat/text generation responses
GENERATION_MODEL = "gemini-2.5-flash"

# Model used to convert text into embedding vectors
EMBEDDING_MODEL = "gemini-embedding-001"

# --- ChromaDB Settings ---
# Folder path where ChromaDB saves the vector database on your disk
CHROMA_DB_DIR = "./chroma_db"

# Name of the collection (like a table) inside ChromaDB
CHROMA_COLLECTION_NAME = "support_kb"

# --- RAG Chunking Settings ---
# Each document is split into chunks of this many characters
CHUNK_SIZE = 400

# Adjacent chunks share this many characters to avoid cutting mid-sentence
CHUNK_OVERLAP = 40

# How many top matching chunks to retrieve for each user query
TOP_K = 3

# --- Escalation Settings ---
# If best similarity score is below this, escalate to a human agent
CONFIDENCE_THRESHOLD = 0.45

# Keywords that always trigger escalation regardless of score
SENSITIVE_KEYWORDS = [
    "refund", "billing", "duplicate charge", "legal",
    "dispute", "fraud", "cancel subscription", "overcharged"
]

# --- Data Folder ---
# Path to folder containing all your knowledge base documents
DATA_DIR = "./data"
