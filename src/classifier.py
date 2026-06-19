# =============================================================================
# FILE: src/classifier.py
# PURPOSE: Detects which "persona" the user belongs to based on their message.
#
# HOW IT WORKS:
#   1. Takes the user's raw message as input
#   2. Sends it to Gemini with a strict classification prompt
#   3. Gemini returns JSON with: persona, confidence score, reasoning
#
# THREE PERSONAS:
#   - Technical Expert   → uses jargon, asks about APIs/code/configs
#   - Frustrated User    → emotional language, urgency, exclamation marks
#   - Business Executive → focuses on ROI, timelines, business impact
# =============================================================================

import os
import json
from google import genai
from google.genai import types
from src.config import GEMINI_API_KEY, GENERATION_MODEL


def classify_customer_persona(user_message: str) -> dict:
    """
    Analyzes the user's message and classifies it into one of three personas.

    Args:
        user_message (str): The raw text typed by the customer

    Returns:
        dict: {
            "persona": "Technical Expert" | "Frustrated User" | "Business Executive",
            "confidence": float (0.0 to 1.0),
            "reasoning": str
        }
    """

    # Initialize the Gemini client using your API key from .env
    client = genai.Client(api_key=GEMINI_API_KEY)

    # This is the instruction we give Gemini to act as a classifier
    system_instruction = (
        "You are an advanced classification engine. Your task is to analyze the "
        "sentiment, vocabulary, and tone of an incoming support message and classify "
        "it into exactly one of three customer personas:\n\n"
        "1. 'Technical Expert': Uses technical jargon, asks about APIs, code, "
        "   configurations, error logs, or system integrations.\n"
        "2. 'Frustrated User': Uses emotional language, exclamation marks, expresses "
        "   urgency, anger, or desperation. Mentions how long they've been waiting.\n"
        "3. 'Business Executive': Focuses on business impact, ROI, operational "
        "   timelines, and wants brief professional answers without technical details.\n\n"
        "Analyze carefully and provide your evaluation strictly in the requested JSON format."
    )

    # This schema tells Gemini exactly what JSON format to return
    # Gemini will ONLY return this structure — no extra text
    response_schema = {
        "type": "OBJECT",
        "properties": {
            "persona": {
                "type": "STRING",
                "enum": ["Technical Expert", "Frustrated User", "Business Executive"]
            },
            "confidence": {
                "type": "NUMBER"
                # A float like 0.87 meaning 87% confident
            },
            "reasoning": {
                "type": "STRING"
                # Short explanation of why this persona was chosen
            }
        },
        "required": ["persona", "confidence", "reasoning"]
    }

    # Call Gemini API
    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=user_message,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",   # Force JSON output
            response_schema=response_schema,          # Enforce exact structure
            temperature=0.1                           # Low temp = more consistent output
        )
    )

    # Parse JSON string into a Python dictionary and return it
    return json.loads(response.text)


# =============================================================================
# QUICK TEST — run this file directly to test: python src/classifier.py
# =============================================================================
if __name__ == "__main__":
    test_messages = [
        "Our production API key stopped working with a 401 Unauthorized error. Check logs.",
        "I've been waiting for an hour and nothing works!! This is completely unacceptable!",
        "What is the estimated resolution timeline for the billing dispute affecting our account?"
    ]

    for msg in test_messages:
        print(f"\nMessage: {msg}")
        result = classify_customer_persona(msg)
        print(f"Result : {json.dumps(result, indent=2)}")
