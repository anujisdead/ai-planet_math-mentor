"""
OCR module — extracts math text from images.

Primary:   OpenAI Vision (GPT-4o-mini) — excellent at math notation, handwriting.
Fallback:  Tesseract — used only if OpenAI API is unavailable.
"""

import io
import base64
from PIL import Image
from openai import OpenAI
from config import OPENAI_API_KEY, LLM_MODEL


client = OpenAI(api_key=OPENAI_API_KEY)

VISION_SYSTEM_PROMPT = """You are a precise math OCR system. Extract ALL mathematical text from this image exactly as written.

Rules:
- Reproduce every equation, expression, and text label faithfully
- Use standard notation: x^2 for superscripts, sqrt(x) for square roots, fractions as (a)/(b)
- Preserve the logical structure (numbered steps, separate equations on separate lines)
- If the image contains a word problem, reproduce the full problem text
- If handwriting is unclear, give your best interpretation and append [unclear] to uncertain parts
- Do NOT solve the problem — only extract what is written
- Output ONLY the extracted text, nothing else
"""


def extract_text_from_image(image_bytes: bytes) -> dict:
    """
    Extract text from an image using OpenAI Vision (primary) or Tesseract (fallback).

    Args:
        image_bytes: Raw image bytes (JPG/PNG)

    Returns:
        dict: {"text": str, "confidence": float, "method": str, "details": list}
    """
    # ── Primary: OpenAI Vision ──────────────────────────────────────
    try:
        result = _extract_with_vision(image_bytes)
        if result["text"].strip():
            return result
    except Exception as e:
        pass  # Fall through to Tesseract

    # ── Fallback: Tesseract ─────────────────────────────────────────
    return _extract_with_tesseract(image_bytes)


def _extract_with_vision(image_bytes: bytes) -> dict:
    """Extract text using OpenAI GPT-4o-mini vision."""
    # Encode image as base64
    b64_image = base64.b64encode(image_bytes).decode("utf-8")

    # Detect format from bytes
    if image_bytes[:4] == b'\x89PNG':
        media_type = "image/png"
    else:
        media_type = "image/jpeg"

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": VISION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{media_type};base64,{b64_image}",
                            "detail": "high",
                        },
                    },
                    {
                        "type": "text",
                        "text": "Extract all mathematical text and equations from this image exactly as written.",
                    },
                ],
            },
        ],
        max_tokens=2048,
        temperature=0.1,
    )

    extracted = response.choices[0].message.content.strip()

    # Estimate confidence: high if no [unclear] markers, lower otherwise
    unclear_count = extracted.lower().count("[unclear]")
    if unclear_count == 0:
        confidence = 92.0
    elif unclear_count <= 2:
        confidence = 70.0
    else:
        confidence = 45.0

    return {
        "text": extracted,
        "confidence": confidence,
        "method": "openai_vision",
        "details": [{"note": f"Extracted via {LLM_MODEL} vision, {unclear_count} unclear segments"}],
    }


def _extract_with_tesseract(image_bytes: bytes) -> dict:
    """Fallback: extract text using Tesseract OCR."""
    try:
        import pytesseract
    except ImportError:
        return {
            "text": "",
            "confidence": 0.0,
            "method": "none",
            "details": [],
            "error": "Both OpenAI Vision and Tesseract unavailable.",
        }

    try:
        image = Image.open(io.BytesIO(image_bytes))
        if image.mode != "RGB":
            image = image.convert("RGB")

        # Get detailed OCR data with confidence
        data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)

        words = []
        confidences = []
        for i, text in enumerate(data["text"]):
            text = text.strip()
            if text:
                words.append(text)
                conf = int(data["conf"][i])
                if conf > 0:
                    confidences.append(conf)

        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        full_text = pytesseract.image_to_string(image).strip()

        return {
            "text": full_text,
            "confidence": avg_confidence,
            "method": "tesseract",
            "details": [
                {"word": w, "confidence": c}
                for w, c in zip(words[:20], confidences[:20])
            ],
        }

    except Exception as e:
        return {
            "text": "",
            "confidence": 0.0,
            "method": "tesseract_error",
            "details": [],
            "error": str(e),
        }
