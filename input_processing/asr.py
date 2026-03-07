"""
ASR module — converts speech to text using OpenAI Whisper.
"""

import os
import re
import tempfile

# Prevent OpenMP crash on macOS when Whisper/PyTorch loads
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


# Math phrase substitutions for post-processing
MATH_SUBSTITUTIONS = [
    (r"\bsquare root of\b", "√"),
    (r"\bcube root of\b", "∛"),
    (r"\braised to the power of\b", "^"),
    (r"\bto the power of\b", "^"),
    (r"\bto the power\b", "^"),
    (r"\bsquared\b", "²"),
    (r"\bcubed\b", "³"),
    (r"\bx squared\b", "x²"),
    (r"\bx cubed\b", "x³"),
    (r"\bplus or minus\b", "±"),
    (r"\bgreater than or equal to\b", "≥"),
    (r"\bless than or equal to\b", "≤"),
    (r"\bgreater than\b", ">"),
    (r"\bless than\b", "<"),
    (r"\bnot equal to\b", "≠"),
    (r"\binfinity\b", "∞"),
    (r"\bpi\b", "π"),
    (r"\btheta\b", "θ"),
    (r"\balpha\b", "α"),
    (r"\bbeta\b", "β"),
    (r"\bdelta\b", "δ"),
    (r"\bsigma\b", "σ"),
    (r"\bintegral of\b", "∫"),
    (r"\bsummation of\b", "Σ"),
    (r"\bderivative of\b", "d/dx"),
]


def post_process_math_transcript(text: str) -> str:
    """Apply math-specific substitutions to a transcript."""
    result = text
    for pattern, replacement in MATH_SUBSTITUTIONS:
        result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)
    return result


def transcribe_audio(audio_bytes: bytes, filename: str = "audio.wav") -> dict:
    """
    Transcribe audio using OpenAI Whisper API.

    Args:
        audio_bytes: Raw audio file bytes
        filename: Original filename (needed by API for format detection)

    Returns:
        dict: {"text": str, "confidence": float, "raw_text": str}
    """
    from openai import OpenAI
    from config import OPENAI_API_KEY
    
    if not OPENAI_API_KEY:
        return {
            "text": "",
            "raw_text": "",
            "confidence": 0.0,
            "error": "OPENAI_API_KEY is not set in environment or config.py."
        }

    try:
        client = OpenAI(api_key=OPENAI_API_KEY)
        
        # Save audio to temp file (OpenAI API needs a file object with a name)
        suffix = os.path.splitext(filename)[1] or ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            with open(tmp_path, "rb") as audio_file:
                # We request verbose_json to get word-level confidences, 
                # but for simplicity we can just use normal json and assign a high confidence 
                # if successful, since OpenAI's API is very accurate.
                response = client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file,
                    response_format="verbose_json"
                )

            raw_text = response.text.strip()
            processed_text = post_process_math_transcript(raw_text)

            # Estimate confidence: API verbose_json includes segments with avg_logprob
            segments = getattr(response, "segments", [])
            if segments:
                avg_logprob = sum(s.get("avg_logprob", -1) if isinstance(s, dict) else getattr(s, "avg_logprob", -1) for s in segments) / len(segments)
                # Convert log probability to a 0-1 confidence score
                confidence = max(0.0, min(1.0, 1.0 + avg_logprob))
            else:
                confidence = 0.95  # fallback if parsing segments fails

            return {
                "text": processed_text,
                "raw_text": raw_text,
                "confidence": confidence,
            }
        finally:
            os.unlink(tmp_path)

    except Exception as e:
        return {
            "text": "",
            "raw_text": "",
            "confidence": 0.0,
            "error": str(e),
        }
