"""
Text input module — simple pass-through with basic cleanup.
"""

import re


def clean_text_input(text: str) -> dict:
    """
    Clean up typed text input.

    Args:
        text: Raw typed input

    Returns:
        dict: {"text": str, "confidence": float}
    """
    cleaned = text.strip()

    # Remove excessive whitespace
    cleaned = re.sub(r'\s+', ' ', cleaned)

    # Remove common copy-paste artifacts
    cleaned = cleaned.replace('\u200b', '')  # zero-width space
    cleaned = cleaned.replace('\u00a0', ' ')  # non-breaking space

    return {
        "text": cleaned,
        "confidence": 100.0,  # Direct text input is always high confidence
    }
