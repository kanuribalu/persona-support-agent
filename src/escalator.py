# =============================================================================
# FILE: src/escalator.py
# PURPOSE: Decides when the AI cannot handle a query and must pass to a human.
#
# ESCALATION TRIGGERS (any one of these causes escalation):
#   1. LOW CONFIDENCE  → best similarity score < 0.45 (AI found no good match)
#   2. SENSITIVE TOPIC → billing, refund, legal, fraud detected in message
#   3. EMPTY CONTEXT   → no documents retrieved at all
#
# OUTPUT:
#   A structured JSON "handoff package" that gives the human agent all context
#   they need to resolve the issue without asking the customer to repeat themselves.
# =============================================================================

import json
from src.config import CONFIDENCE_THRESHOLD, SENSITIVE_KEYWORDS


def check_escalation(user_query: str, context_chunks: list) -> dict:
    """
    Evaluates whether the current query should be escalated to a human agent.

    Args:
        user_query     (str) : The user's original message
        context_chunks (list): Retrieved document chunks from the RAG pipeline

    Returns:
        dict: {
            "should_escalate": bool,
            "reason": str   (explanation of why escalation was triggered)
        }
    """

    # --- Trigger 1: No context chunks retrieved at all ---
    if not context_chunks:
        return {
            "should_escalate": True,
            "reason": "No relevant documents found in the knowledge base."
        }

    # --- Trigger 2: Best similarity score is too low ---
    best_score = max(chunk["score"] for chunk in context_chunks)
    if best_score < CONFIDENCE_THRESHOLD:
        return {
            "should_escalate": True,
            "reason": f"Low retrieval confidence (best score: {best_score:.2f}, threshold: {CONFIDENCE_THRESHOLD}). "
                      f"The documents may not contain information relevant to this query."
        }

    # --- Trigger 3: Sensitive keywords detected in the query ---
    query_lower = user_query.lower()
    detected_keywords = [kw for kw in SENSITIVE_KEYWORDS if kw in query_lower]
    if detected_keywords:
        return {
            "should_escalate": True,
            "reason": f"Sensitive topic detected: {', '.join(detected_keywords)}. "
                      f"Billing and financial issues require human review."
        }

    # --- No escalation needed ---
    return {
        "should_escalate": False,
        "reason": "Query is within AI handling capability."
    }


def generate_handoff_json(user_query: str, persona: str, context_chunks: list, escalation_reason: str) -> str:
    """
    Creates a structured JSON summary for the human agent who will take over.

    This ensures the human agent instantly understands:
    - Who the customer is (persona type)
    - What they asked
    - What the AI found (or didn't find)
    - Why it was escalated
    - What action is recommended

    Args:
        user_query        (str) : The user's original message
        persona           (str) : Classified persona (e.g., "Frustrated User")
        context_chunks    (list): Best retrieved document chunks (may be empty)
        escalation_reason (str) : Why this was escalated

    Returns:
        str: A formatted JSON string for human agent display
    """

    # Build list of sources that were checked (even if score was low)
    attempted_sources = list(set(c["source"] for c in context_chunks)) if context_chunks else []
    best_score = max((c["score"] for c in context_chunks), default=0.0)

    # Detect what kind of sensitive issue this might be
    query_lower = user_query.lower()
    issue_category = "General Support"
    if any(kw in query_lower for kw in ["billing", "charge", "refund", "payment"]):
        issue_category = "Billing / Financial"
    elif any(kw in query_lower for kw in ["legal", "fraud", "dispute"]):
        issue_category = "Legal / Compliance"
    elif any(kw in query_lower for kw in ["api", "token", "401", "403", "error"]):
        issue_category = "Technical / API"
    elif any(kw in query_lower for kw in ["password", "login", "account", "reset"]):
        issue_category = "Account Access"

    handoff_data = {
        "ticket_type": "HUMAN_ESCALATION",
        "issue_category": issue_category,
        "customer_persona": persona,
        "original_query": user_query,
        "escalation_reason": escalation_reason,
        "retrieval_summary": {
            "sources_checked": attempted_sources,
            "best_confidence_score": round(best_score, 4),
            "confidence_threshold": CONFIDENCE_THRESHOLD
        },
        "recommended_actions": _get_recommendations(issue_category, persona),
        "priority": _get_priority(persona, issue_category)
    }

    return json.dumps(handoff_data, indent=2)


def _get_recommendations(issue_category: str, persona: str) -> list:
    """
    Returns recommended actions for the human agent based on issue type and persona.
    """
    base_recommendations = {
        "Billing / Financial": [
            "Pull up customer's billing history and verify transaction records",
            "Check for any known billing system issues in the past 30 days",
            "Initiate refund process if duplicate charge is confirmed",
            "Contact customer within 2 business hours"
        ],
        "Legal / Compliance": [
            "Escalate immediately to Legal and Compliance team",
            "Do not make any promises or commitments to the customer",
            "Document all interaction details for audit trail"
        ],
        "Technical / API": [
            "Review customer's API key status in admin dashboard",
            "Check server logs for 401/403 error patterns",
            "Verify account subscription tier and API rate limits"
        ],
        "Account Access": [
            "Verify customer identity using secondary authentication",
            "Manually trigger password reset from admin panel",
            "Check for account lockout flags"
        ],
        "General Support": [
            "Review conversation history for context",
            "Check if the issue is documented in the internal escalation log",
            "Follow standard support resolution protocol"
        ]
    }

    recommendations = base_recommendations.get(issue_category, base_recommendations["General Support"])

    # Add persona-specific communication tip
    if persona == "Frustrated User":
        recommendations.append("⚠️ Customer is frustrated — start with a sincere apology and provide an immediate resolution ETA")
    elif persona == "Business Executive":
        recommendations.append("📊 Customer expects brief, professional communication — skip technical details, focus on resolution timeline")
    elif persona == "Technical Expert":
        recommendations.append("🔧 Customer is technically savvy — provide detailed diagnostic info and root-cause analysis")

    return recommendations


def _get_priority(persona: str, issue_category: str) -> str:
    """Determines ticket priority based on persona and issue type."""
    if issue_category in ["Legal / Compliance", "Billing / Financial"]:
        return "HIGH"
    if persona == "Frustrated User":
        return "HIGH"
    if persona == "Business Executive":
        return "MEDIUM"
    return "NORMAL"


# =============================================================================
# QUICK TEST — run: python src/escalator.py
# =============================================================================
if __name__ == "__main__":
    # Test Case 1: Low confidence (simulated)
    low_conf_chunks = [{"source": "billing_policy", "score": 0.31, "text": "Some text..."}]
    result1 = check_escalation("I need a refund now", low_conf_chunks)
    print("Test 1 (low confidence):", result1)

    # Test Case 2: Sensitive keyword
    good_chunks = [{"source": "billing_policy", "score": 0.82, "text": "Billing info..."}]
    result2 = check_escalation("I have a duplicate charge on my billing statement!", good_chunks)
    print("Test 2 (sensitive keyword):", result2)

    if result2["should_escalate"]:
        handoff = generate_handoff_json(
            "I have a duplicate charge on my billing statement!",
            "Frustrated User",
            good_chunks,
            result2["reason"]
        )
        print("\nHandoff JSON:")
        print(handoff)
