# =============================================================================
# FILE: src/generator.py
# PURPOSE: Generates the final AI response adapted to the customer's persona.
#
# HOW IT WORKS:
#   1. Receives: user query + classified persona + retrieved document chunks
#   2. Checks escalation conditions first (via escalator.py)
#   3. If safe to proceed → builds a persona-specific system prompt
#   4. Injects document chunks as grounded context (prevents hallucination)
#   5. Calls Gemini to generate the final adaptive response
#
# THREE RESPONSE STYLES:
#   - Technical Expert   → detailed, code blocks, root-cause analysis
#   - Frustrated User    → empathetic, simple bullets, reassuring tone
#   - Business Executive → brief, professional, timeline-focused
# =============================================================================

import os
from google import genai
from google.genai import types
from src.config import GEMINI_API_KEY, GENERATION_MODEL
from src.escalator import check_escalation, generate_handoff_json


# =============================================================================
# PERSONA PROMPT TEMPLATES
# Each template instructs Gemini to behave differently for the same question
# =============================================================================

PERSONA_PROMPTS = {

    "Technical Expert": """You are a Senior Systems Engineer and Technical Support Specialist.

COMMUNICATION STYLE:
- Be precise, structured, and technically comprehensive
- Use proper technical terminology (HTTP status codes, headers, endpoints)
- Provide step-by-step diagnostic procedures
- Include code blocks, configuration examples, and command-line instructions where relevant
- Reference specific error codes, log patterns, and system behaviors
- Structure your response with clear sections (Root Cause, Steps to Resolve, Verification)
""",

    "Frustrated User": """You are a deeply empathetic Customer Care Specialist.

COMMUNICATION STYLE:
- ALWAYS begin with a warm, sincere validation of their frustration (1-2 sentences)
  Example: "I completely understand how inconvenient this must be, and I sincerely apologize..."
- Use simple, clear everyday language — absolutely no technical jargon
- Structure steps as numbered bullet points for easy following
- Keep each step short (1 sentence max)
- End with a reassuring statement about resolution
- Show urgency — the customer is upset and needs quick, clear help
""",

    "Business Executive": """You are a concise Client Relations Director.

COMMUNICATION STYLE:
- Start directly with the answer or status — no preamble
- Focus on: business impact, resolution timeline, and next steps
- Keep the ENTIRE response under 150 words
- Use professional language — no technical jargon or configuration details
- Format as: Summary (1-2 sentences) → Resolution Timeline → Next Steps (2-3 bullets)
- Treat the customer as a busy decision-maker who values brevity and results
"""
}


def generate_adaptive_response(user_query: str, persona: str, context_chunks: list) -> dict:
    """
    Main function that generates a persona-adapted AI response.

    Args:
        user_query     (str) : The customer's support message
        persona        (str) : Classified persona from classifier.py
        context_chunks (list): Retrieved document chunks from rag_pipeline.py

    Returns:
        dict: {
            "escalated"       : bool,
            "persona"         : str,
            "response"        : str  (the AI's reply to show to the user),
            "handoff_summary" : str or None  (JSON string if escalated, else None),
            "context_used"    : list (which document sources were used)
        }
    """

    # ------------------------------------------------------------------
    # STEP 1: Check if this query should be escalated to a human agent
    # ------------------------------------------------------------------
    escalation_check = check_escalation(user_query, context_chunks)

    if escalation_check["should_escalate"]:
        # Generate a structured handoff JSON for the human agent
        handoff_json = generate_handoff_json(
            user_query=user_query,
            persona=persona,
            context_chunks=context_chunks,
            escalation_reason=escalation_check["reason"]
        )

        return {
            "escalated": True,
            "persona": persona,
            "response": (
                "I apologize, but this query requires personal attention from our specialist team. "
                "I've created a detailed support ticket and a human agent will contact you shortly. "
                f"\n\n**Reason:** {escalation_check['reason']}"
            ),
            "handoff_summary": handoff_json,
            "context_used": []
        }

    # ------------------------------------------------------------------
    # STEP 2: Select the persona-specific system prompt template
    # ------------------------------------------------------------------
    # Fall back to Frustrated User template if persona is unrecognized
    persona_instructions = PERSONA_PROMPTS.get(persona, PERSONA_PROMPTS["Frustrated User"])

    # ------------------------------------------------------------------
    # STEP 3: Build the grounded context string from retrieved documents
    # ------------------------------------------------------------------
    # This is the core of RAG — we inject real document content into the prompt
    # so the AI can ONLY answer from factual knowledge, not hallucinations
    context_text = "\n\n".join([
        f"--- Source: [{chunk['source']}] (Relevance: {chunk['score']:.2f}) ---\n{chunk['text']}"
        for chunk in context_chunks
    ])

    sources_used = list(set(chunk["source"] for chunk in context_chunks))

    # ------------------------------------------------------------------
    # STEP 4: Assemble the complete system prompt
    # ------------------------------------------------------------------
    full_system_prompt = f"""{persona_instructions}

================================================================================
CRITICAL INSTRUCTIONS — FOLLOW STRICTLY:
================================================================================
1. Base your response ONLY on the FACTUAL CONTEXT DOCUMENTS provided below.
2. Do NOT hallucinate, assume, or invent information not found in the documents.
3. If the documents do not contain enough info, say: "I'll need to check further 
   on this specific issue" — do NOT make up an answer.
4. Adapt your tone and structure exactly to the persona style described above.
================================================================================

FACTUAL CONTEXT DOCUMENTS:
{context_text}
================================================================================
"""

    # ------------------------------------------------------------------
    # STEP 5: Call Gemini to generate the final response
    # ------------------------------------------------------------------
    client = genai.Client(api_key=GEMINI_API_KEY)

    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=user_query,
        config=types.GenerateContentConfig(
            system_instruction=full_system_prompt,
            temperature=0.2,      # Low temperature = focused, consistent responses
            max_output_tokens=800  # Limit response length
        )
    )

    return {
        "escalated": False,
        "persona": persona,
        "response": response.text,
        "handoff_summary": None,
        "context_used": sources_used
    }


# =============================================================================
# QUICK TEST — run: python src/generator.py
# =============================================================================
if __name__ == "__main__":
    # Simulate what the full pipeline would pass in
    sample_chunks = [
        {
            "text": "To authenticate with the API, include your token in the Authorization header: "
                    "Authorization: Bearer YOUR_API_KEY. A 401 error means the key is invalid or missing.",
            "source": "api_troubleshooting",
            "score": 0.88
        }
    ]

    print("=== Test: Technical Expert ===")
    result = generate_adaptive_response(
        "I keep getting 401 errors on your API. What are the correct header parameters?",
        "Technical Expert",
        sample_chunks
    )
    print(f"Escalated: {result['escalated']}")
    print(f"Response:\n{result['response']}")

    print("\n=== Test: Frustrated User ===")
    result2 = generate_adaptive_response(
        "Nothing is working!! I've tried everything for 2 hours!",
        "Frustrated User",
        sample_chunks
    )
    print(f"Response:\n{result2['response']}")
