# Complete Project Guide: Persona-Adaptive Support Agent
## Full Code Explanation + GitHub Submission Steps

---

## PART 1: WHAT EACH FILE DOES (Brief Explanation)

---

### `.env` — Your Secret Key File
```
GEMINI_API_KEY="your_actual_gemini_api_key_here"
```
**What it does:** Stores your Gemini API key safely. Never put the actual key
directly in your Python code. The `.gitignore` file prevents this from uploading
to GitHub so your key stays private.

---

### `requirements.txt` — Library List
```
google-genai        → Talk to Gemini AI (chat + embeddings)
streamlit           → Build the chat web interface
chromadb            → Local vector database to store document embeddings
langchain-text-splitters → Split large documents into small chunks
pypdf               → Read and extract text from PDF files
python-dotenv       → Load the .env file into Python
```

---

### `src/config.py` — Central Settings
**What it does:** One place for ALL configuration values.
If you want to change chunk size, threshold, or model name — change it here.
Every other file imports from here.

Key values:
- `CHUNK_SIZE = 400` → each text block is max 400 characters
- `CONFIDENCE_THRESHOLD = 0.45` → below this score, escalate to human
- `TOP_K = 3` → retrieve top 3 matching document chunks per query

---

### `src/classifier.py` — Persona Detector
**What it does:** Takes the user's message → sends to Gemini → gets back a JSON
label saying which type of customer this is.

**Flow:**
```
User message: "My 401 keeps failing on auth endpoint"
      ↓
Gemini analyzes: vocabulary (API, 401, endpoint), tone (technical)
      ↓
Returns: { "persona": "Technical Expert", "confidence": 0.94 }
```

The key trick is `response_schema` — this forces Gemini to return ONLY valid
JSON in exactly the format we defined. No extra text, no surprises.

---

### `src/rag_pipeline.py` — Document Store + Search Engine
**What it does:** This is the core of RAG (Retrieval-Augmented Generation).

**Why RAG?** Without it, the AI might make up ("hallucinate") wrong answers.
RAG forces it to only answer from real documents you provide.

**Ingestion flow (run once):**
```
Document text
  → RecursiveCharacterTextSplitter splits into 400-char chunks
  → Each chunk → Gemini embedding API → 768-number vector
  → Vector + text + metadata stored in ChromaDB permanently
```

**Retrieval flow (every user query):**
```
User query
  → Convert to embedding vector
  → ChromaDB compares to all stored vectors using cosine similarity
  → Returns top-3 most similar chunks
  → These chunks become the "facts" given to the AI
```

**Cosine Similarity math:**
```
similarity = (Q · D) / (||Q|| × ||D||)
Score near 1.0 = very similar meaning
Score near 0.0 = unrelated
```

---

### `src/escalator.py` — Decides When AI Cannot Handle It
**What it does:** Checks 3 conditions. If any is true → escalate to human.

```
Condition 1: Best similarity score < 0.45
             (AI found no relevant documents)

Condition 2: Billing/refund/legal keywords detected
             (Too sensitive for AI to handle)

Condition 3: No context chunks retrieved at all
             (Knowledge base empty or unrelated query)
```

When escalated → generates a structured JSON "handoff package":
```json
{
  "ticket_type": "HUMAN_ESCALATION",
  "issue_category": "Billing / Financial",
  "customer_persona": "Frustrated User",
  "original_query": "I demand a refund...",
  "escalation_reason": "Sensitive topic detected: refund",
  "retrieval_summary": { "best_confidence_score": 0.71 },
  "recommended_actions": ["Pull billing history", "Contact customer in 2 hours"],
  "priority": "HIGH"
}
```

---

### `src/generator.py` — Builds the AI Response
**What it does:** Takes persona + retrieved chunks → builds custom system prompt
→ calls Gemini → returns the final adapted response.

**Three prompt templates:**

| Persona | Prompt Style |
|---------|-------------|
| Technical Expert | "You are a Senior Systems Engineer. Provide root-cause analysis, code blocks, exact parameters..." |
| Frustrated User | "You are an empathetic Customer Care Specialist. Begin with warm validation, use simple bullet steps..." |
| Business Executive | "You are a Client Relations Director. Be brief, professional, focus on timelines. Under 150 words." |

The retrieved document chunks are injected into the prompt as:
```
FACTUAL CONTEXT DOCUMENTS:
--- Source: [api_troubleshooting] (Relevance: 0.88) ---
To authenticate with the API, include Bearer token in Authorization header...
```
This grounds the AI in real facts.

---

### `ingest_all.py` — One-Time Document Loader
**What it does:** Reads all files from `/data`, parses them, and loads them
into ChromaDB. Run this ONCE before starting the app.

Handles:
- `.txt` and `.md` → standard Python file read
- `.pdf` → pypdf extracts text page by page

After running, `./chroma_db/` folder is created with all indexed data.
The app never needs to re-ingest unless you add new documents.

---

### `app.py` — Streamlit Chat Interface
**What it does:** The web UI that users see and type into.

**On each message:**
```
1. classify_customer_persona(user_input)   → get persona
2. pipeline.retrieve_context(user_input)   → get relevant chunks
3. generate_adaptive_response(...)         → get final reply
4. Display persona badge + response
5. If escalated → show warning + JSON handoff
```

`st.cache_resource` ensures ChromaDB loads only once when the app starts,
not on every message (performance optimization).

---

## PART 2: HOW TO PUSH TO GITHUB (Step by Step)

---

### Step 1: Create a GitHub Account
Go to https://github.com and sign up if you don't have an account.

---

### Step 2: Create a New Repository on GitHub

1. Click the **"+"** button (top right) → **"New repository"**
2. Fill in:
   - **Repository name:** `persona-support-agent`
   - **Description:** `AI customer support agent with persona detection and RAG pipeline`
   - **Visibility:** Public (required for assignment submission)
   - Do NOT check "Initialize with README" (you already have one)
3. Click **"Create repository"**
4. Copy the repository URL shown (looks like: `https://github.com/yourusername/persona-support-agent.git`)

---

### Step 3: Install Git (if not already installed)

Check if Git is installed:
```bash
git --version
```

If not installed:
- **Windows:** Download from https://git-scm.com/download/win
- **Mac:** Run `xcode-select --install`
- **Linux:** Run `sudo apt install git`

---

### Step 4: Configure Git with Your Name and Email
```bash
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"
```
This tags your commits with your identity. Run this once.

---

### Step 5: Initialize Git in Your Project Folder
```bash
# Open terminal/command prompt and navigate to your project
cd path/to/persona-support-agent

# Initialize a git repository in this folder
git init
```
This creates a hidden `.git/` folder that tracks all changes.

---

### Step 6: Check What Files Will Be Uploaded
```bash
git status
```
You should see all your project files listed in red (untracked).
Make sure `.env` is NOT listed (it should be ignored by `.gitignore`).

---

### Step 7: Stage All Files for Commit
```bash
git add .
```
The `.` means "add everything". The `.gitignore` file will automatically
exclude `.env` and `chroma_db/` so they are NOT uploaded.

Verify what's staged:
```bash
git status
```
All files should now appear in green.

---

### Step 8: Create Your First Commit
```bash
git commit -m "Initial commit: Persona-Adaptive Support Agent"
```
A commit is a snapshot of your code at this point in time.
The message in quotes describes what this commit contains.

---

### Step 9: Connect to GitHub and Push

```bash
# Connect your local repo to GitHub (replace with YOUR repo URL)
git remote add origin https://github.com/YOUR_USERNAME/persona-support-agent.git

# Rename the default branch to 'main'
git branch -M main

# Push your code to GitHub
git push -u origin main
```

GitHub will ask for your username and password.
**Note:** GitHub no longer accepts passwords — use a Personal Access Token instead.

**How to create a Personal Access Token:**
1. GitHub → Settings → Developer Settings → Personal Access Tokens → Tokens (classic)
2. Click "Generate new token (classic)"
3. Select scopes: check `repo`
4. Click Generate → Copy the token
5. Use this token as your "password" when Git asks

---

### Step 10: Verify Upload
Go to `https://github.com/YOUR_USERNAME/persona-support-agent`
You should see all your files listed.

**Confirm these files ARE present:**
- `app.py`
- `ingest_all.py`
- `requirements.txt`
- `README.md`
- `.env.example`
- `src/` folder with all 5 Python files
- `data/` folder with 3 documents

**Confirm these files are NOT present (private/large):**
- `.env` ← should be missing (contains your API key)
- `chroma_db/` ← should be missing (large binary database)
- `__pycache__/` ← should be missing

---

### Step 11: Future Updates (after making changes)
Every time you update your code:
```bash
git add .
git commit -m "Brief description of what you changed"
git push
```

---

## PART 3: DEPLOYMENT TO STREAMLIT CLOUD (Free Live URL)

---

### Step 1: Go to Streamlit Cloud
Visit: https://share.streamlit.io
Sign in with your GitHub account.

### Step 2: Create New App
1. Click **"New app"**
2. **Repository:** select `persona-support-agent`
3. **Branch:** `main`
4. **Main file path:** `app.py`
5. Click **"Advanced settings"**

### Step 3: Add Your Secret API Key
Under "Secrets", add:
```toml
GEMINI_API_KEY = "your_actual_gemini_api_key_here"
```
This keeps your key secure even on the live deployment.

### Step 4: Deploy
Click **"Deploy!"**

Wait 2-3 minutes. You'll get a live URL like:
`https://your-username-persona-support-agent-app-xxxx.streamlit.app`

**This is the "Published Project Link" required for submission.**

---

### IMPORTANT: Before Deploying
You must also push the pre-ingested ChromaDB database OR handle ingestion on
startup. Simplest approach — add this to the top of `app.py`:

```python
import os
from ingest_all import ingest_all_documents

# Auto-ingest if DB is empty (first deploy)
if not os.path.exists("./chroma_db") or len(os.listdir("./chroma_db")) == 0:
    ingest_all_documents()
```

---

## PART 4: SUBMISSION CHECKLIST

| Item | Where | Status |
|------|--------|--------|
| GitHub Repository (public) | https://github.com/YOU/persona-support-agent | [ ] |
| Live Deployed URL | https://....streamlit.app | [ ] |
| Screen Recording (3-5 min) | Loom / YouTube unlisted / Google Drive | [ ] |

**Screen Recording should cover:**
1. Show the GitHub repository and explain the folder structure
2. Run `python ingest_all.py` and show the output
3. Run `streamlit run app.py` and demonstrate all 5 test cases
4. Show persona detection badge changing for different messages
5. Demonstrate the escalation JSON for a billing/refund query
6. Briefly walk through 2-3 key code files explaining how they work

---

## QUICK COMMAND REFERENCE

```bash
# First time setup
pip install -r requirements.txt
cp .env.example .env          # Then add your API key to .env
python ingest_all.py          # Load documents into ChromaDB (once)
streamlit run app.py          # Start the web app

# Git workflow
git add .
git commit -m "your message"
git push

# Test individual modules
python src/classifier.py      # Test persona detection
python src/rag_pipeline.py    # Test document retrieval
python src/escalator.py       # Test escalation logic
python src/generator.py       # Test response generation
```
