# Persona-Adaptive Customer Support Agent

An intelligent customer support chatbot that detects the user's communication style and adapts its response tone accordingly — powered by **Google Gemini** and a **ChromaDB RAG pipeline**.

---

## Architecture Diagram

```
[User Message]
      |
      v
[Persona Classifier]  ──>  Gemini API  ──>  JSON: { persona, confidence, reasoning }
      |
      v
[RAG Pipeline]
   1. Embed query via Gemini text-embedding-004
   2. Cosine similarity search in ChromaDB
   3. Return Top-3 matching document chunks
      |
      v
[Escalation Check]
   - Score < 0.45?  ──>  YES  ──>  [Generate Handoff JSON]  ──>  Human Agent
   - Sensitive keyword?           
      |
      | NO
      v
[Adaptive Generator]
   - Technical Expert   -> detailed, code blocks, root-cause analysis
   - Frustrated User    -> empathetic, simple steps, reassuring tone  
   - Business Executive -> brief, professional, timeline-focused
      |
      v
[Streamlit Chat UI]  ──>  User sees persona-adapted response
```

---

## Project Structure

```
persona-support-agent/
├── data/
│   ├── api_troubleshooting.md       # API errors, auth, webhooks
│   ├── billing_policy.txt           # Plans, refunds, disputes
│   └── password_reset_guide.pdf     # Account recovery steps
│
├── src/
│   ├── __init__.py                  # Makes src/ a Python package
│   ├── config.py                    # All settings in one place
│   ├── classifier.py                # Detects user persona via Gemini
│   ├── rag_pipeline.py              # ChromaDB vector store + retrieval
│   ├── generator.py                 # Builds adaptive prompts + calls Gemini
│   └── escalator.py                 # Escalation logic + handoff JSON
│
├── app.py                           # Streamlit chat UI
├── ingest_all.py                    # One-time document loader script
├── requirements.txt                 # Python dependencies
├── .env.example                     # Template for your API key
├── .gitignore                       # Excludes .env and chroma_db/
└── README.md                        # This file
```

---

## Setup Instructions

### Step 1: Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/persona-support-agent.git
cd persona-support-agent
```

### Step 2: Create and activate a virtual environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Set up your API key
```bash
# Copy the example file
cp .env.example .env

# Open .env and paste your Gemini API key
# GEMINI_API_KEY="your_actual_key_here"
```
Get your free Gemini API key at: https://aistudio.google.com/app/apikey

### Step 5: Ingest knowledge base documents (run ONCE)
```bash
python ingest_all.py
```
This reads all files in `/data`, splits them into chunks, generates embeddings, and saves them to ChromaDB in `./chroma_db/`.

### Step 6: Launch the app
```bash
streamlit run app.py
```
Open your browser to: **http://localhost:8501**

---

## Test Scenarios

| # | Message | Expected Persona | Expected Behavior |
|---|---------|-----------------|-------------------|
| 1 | "Nothing loads on your interface!! Been trying for an hour!" | Frustrated User | Empathetic opener, simple numbered steps |
| 2 | "What are the header parameters for bearer token authentication?" | Technical Expert | Code blocks, HTTP headers, exact specs |
| 3 | "We need a billing dispute resolution timeline for our operations" | Business Executive | Short, professional, ETA focused |
| 4 | "Getting 500 errors on your database integration" | Technical Expert | Step-by-step diagnostics, error codes |
| 5 | "I demand a refund for duplicate billing charges!" | Frustrated User | **Escalation triggered** — handoff JSON generated |

---

## Key Technologies

| Component | Technology |
|-----------|-----------|
| LLM | Google Gemini 2.5 Flash |
| Embeddings | Gemini text-embedding-004 |
| Vector DB | ChromaDB (local persistent) |
| Chunking | LangChain RecursiveCharacterTextSplitter |
| PDF Parsing | pypdf |
| Web UI | Streamlit |
| Env Management | python-dotenv |

---

## Deployment (Streamlit Cloud — Free)

1. Push your code to GitHub (see GitHub section below)
2. Go to https://share.streamlit.io
3. Click "New App" → connect your GitHub repo
4. Set `app.py` as the main file
5. Under **Secrets**, add: `GEMINI_API_KEY = "your_key_here"`
6. Click Deploy

---

## Environment Variables

| Variable | Description |
|----------|-------------|
| `GEMINI_API_KEY` | Your Google Gemini API key (required) |
