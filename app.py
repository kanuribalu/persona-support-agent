# =============================================================================
# FILE: app.py
# PURPOSE: Main Streamlit web application — the chat UI the user interacts with.
#
# HOW TO RUN:
#   streamlit run app.py
#
# WHAT THIS FILE DOES:
#   1. Displays a chat interface in the browser
#   2. On each user message: runs the full pipeline
#        Message → Classifier → RAG Retrieval → Escalation Check → Generator
#   3. Shows the AI response with persona badge and source info
#   4. If escalated: shows the human handoff JSON instead
# =============================================================================

import streamlit as st
from dotenv import load_dotenv
from src.classifier import classify_customer_persona
from src.rag_pipeline import LocalRAGPipeline
from src.generator import generate_adaptive_response

# Load environment variables from .env file
load_dotenv()

# =============================================================================
# PAGE CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="Persona-Adaptive Support Agent",
    page_icon="🤖",
    layout="wide"
)

# =============================================================================
# INITIALIZE RAG PIPELINE (only once, cached for performance)
# Using st.cache_resource prevents re-loading ChromaDB on every page refresh
# =============================================================================
@st.cache_resource
def load_rag_pipeline():
    """Load ChromaDB once and reuse across all sessions."""
    return LocalRAGPipeline()


pipeline = load_rag_pipeline()

# =============================================================================
# SIDEBAR — Information Panel
# =============================================================================
with st.sidebar:
    st.title("ℹ️ System Info")
    st.markdown("---")

    st.markdown("### 🎭 Persona Types")
    st.markdown("""
    | Persona | Behavior |
    |---------|----------|
    | 🔧 Technical Expert | Code blocks, detailed steps |
    | 😤 Frustrated User | Empathetic, simple bullets |
    | 💼 Business Executive | Brief, professional |
    """)

    st.markdown("---")
    st.markdown("### ⚠️ Escalation Triggers")
    st.markdown("""
    - Confidence score < 0.45
    - Billing / refund keywords
    - No documents found
    """)

    st.markdown("---")
    st.markdown("### 📊 DB Status")
    chunk_count = pipeline.get_document_count()
    if chunk_count == 0:
        st.error(f"⚠️ 0 chunks in DB\nRun: `python ingest_all.py`")
    else:
        st.success(f"✅ {chunk_count} chunks indexed")

    st.markdown("---")
    st.markdown("### 🧪 Try These Queries")
    st.markdown("""
    1. *"My API key gives 401 errors"*
    2. *"Nothing works!! Been waiting an hour!"*
    3. *"What is the billing dispute timeline?"*
    4. *"I need a refund for duplicate charges!"*
    """)

# =============================================================================
# MAIN CHAT INTERFACE
# =============================================================================
st.title("🤖 Persona-Adaptive Customer Support Agent")
st.caption("Powered by Google Gemini + ChromaDB RAG Pipeline")
st.markdown("---")

# Initialize chat history in session state (persists during the browser session)
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display all previous messages in the chat
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        # If this was an escalated assistant message, show the JSON too
        if message.get("handoff_json"):
            with st.expander("📋 Human Agent Handoff Package", expanded=False):
                st.code(message["handoff_json"], language="json")

        # Show metadata for assistant messages
        if message.get("metadata"):
            meta = message["metadata"]
            cols = st.columns(3)
            cols[0].caption(f"🎭 Persona: **{meta.get('persona', 'N/A')}**")
            cols[1].caption(f"📁 Sources: **{', '.join(meta.get('sources', [])) or 'None'}**")
            cols[2].caption(f"🔄 {'🚨 Escalated' if meta.get('escalated') else '✅ AI Handled'}")

# =============================================================================
# HANDLE NEW USER INPUT
# =============================================================================
if user_input := st.chat_input("Describe your support issue..."):

    # Validate that documents are loaded
    if pipeline.get_document_count() == 0:
        st.error("⚠️ Knowledge base is empty! Please run `python ingest_all.py` first.")
        st.stop()

    # Display user message immediately
    with st.chat_message("user"):
        st.markdown(user_input)

    # Save user message to history
    st.session_state.messages.append({"role": "user", "content": user_input})

    # ------------------------------------------------------------------
    # RUN THE FULL PIPELINE
    # ------------------------------------------------------------------
    with st.chat_message("assistant"):

        # Show a spinner while processing (API calls take a few seconds)
        with st.spinner("Analyzing your message..."):

            # STEP 1: Classify persona
            persona_result = classify_customer_persona(user_input)
            persona = persona_result["persona"]
            confidence = persona_result["confidence"]

            # STEP 2: Retrieve relevant document chunks
            context_chunks = pipeline.retrieve_context(user_input, top_k=3)

            # STEP 3: Generate adaptive response (includes escalation check)
            result = generate_adaptive_response(user_input, persona, context_chunks)

        # ------------------------------------------------------------------
        # DISPLAY THE RESPONSE
        # ------------------------------------------------------------------

        # Show persona detection badge
        persona_emoji = {"Technical Expert": "🔧", "Frustrated User": "😤", "Business Executive": "💼"}
        emoji = persona_emoji.get(persona, "👤")
        st.info(f"{emoji} **Detected Persona:** {persona} (Confidence: {confidence:.0%})")

        if result["escalated"]:
            # ESCALATED: Show warning and the human handoff JSON
            st.warning("🚨 This query has been escalated to a human support agent.")
            st.markdown(result["response"])

            with st.expander("📋 Human Agent Handoff Package — Click to View", expanded=True):
                st.code(result["handoff_summary"], language="json")

        else:
            # NORMAL: Show the AI-generated response
            st.markdown(result["response"])

            # Show which documents were used as sources
            if result.get("context_used"):
                st.caption(f"📁 Answer sourced from: **{', '.join(result['context_used'])}**")

        # ------------------------------------------------------------------
        # SHOW RETRIEVAL DETAILS (expandable debug info)
        # ------------------------------------------------------------------
        if context_chunks:
            with st.expander("🔍 Retrieved Document Chunks (Debug View)", expanded=False):
                for i, chunk in enumerate(context_chunks):
                    st.markdown(f"**Chunk {i+1}** — Source: `{chunk['source']}` | Score: `{chunk['score']:.4f}`")
                    st.text(chunk["text"][:200] + "..." if len(chunk["text"]) > 200 else chunk["text"])
                    st.markdown("---")

    # Save assistant message to history with metadata
    st.session_state.messages.append({
        "role": "assistant",
        "content": result["response"],
        "handoff_json": result.get("handoff_summary"),
        "metadata": {
            "persona": persona,
            "escalated": result["escalated"],
            "sources": result.get("context_used", [])
        }
    })

# =============================================================================
# FOOTER
# =============================================================================
st.markdown("---")
st.caption("Adsparkx AI Assignment | Built with Google Gemini + ChromaDB + Streamlit")
