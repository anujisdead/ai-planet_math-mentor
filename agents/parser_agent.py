"""
Parser Agent — cleans OCR/ASR output, identifies topic, extracts structured problem.
"""

import json
import time
from agents.base import Agent, AgentResult


PARSER_SYSTEM_PROMPT = """You are a math problem parser. Your job is to:
1. Clean up raw input text (fix OCR/ASR artifacts, typos, garbled characters)
2. Identify the math topic (algebra, probability, calculus, linear_algebra, trigonometry)
3. Extract variables and constraints
4. Determine if the question needs clarification

Output ONLY valid JSON with this exact structure:
{
  "problem_text": "clean, well-formatted version of the math problem",
  "topic": "one of: algebra, probability, calculus, linear_algebra, trigonometry",
  "variables": ["list", "of", "variables"],
  "constraints": ["list of constraints like x > 0"],
  "needs_clarification": false,
  "clarification_reason": "reason if needs_clarification is true, else empty string",
  "confidence": 0.95
}

Rules:
- Fix obvious OCR errors (e.g., "l" → "1", "O" → "0" in numeric contexts)
- Normalize math notation (e.g., "x^2" for x squared, "sqrt(x)" for square root)
- If the input is too garbled to understand, set needs_clarification=true
- confidence should be 0-1, reflecting how confident you are in your parsing
- Always output valid JSON, nothing else
"""


class ParserAgent(Agent):
    """Parses raw input into structured math problem."""

    def __init__(self):
        super().__init__(
            name="Parser Agent",
            description="Cleans OCR/ASR output and extracts structured math problem"
        )

    def run(self, input_data: dict) -> AgentResult:
        """
        input_data: {"raw_text": str, "input_type": "text"|"image"|"audio"}
        """
        start = time.time()
        raw_text = input_data.get("raw_text", "")
        input_type = input_data.get("input_type", "text")

        user_prompt = f"""Input type: {input_type}
Raw input text:
{raw_text}

Parse this into a clean, structured math problem."""

        try:
            response = self.call_llm(PARSER_SYSTEM_PROMPT, user_prompt)

            # Extract JSON from response
            json_str = response.strip()
            if json_str.startswith("```"):
                json_str = json_str.split("```")[1]
                if json_str.startswith("json"):
                    json_str = json_str[4:]
            json_str = json_str.strip()

            parsed = json.loads(json_str)

            return self._make_result(
                input_data, parsed, raw=response, start_time=start
            )
        except (json.JSONDecodeError, Exception) as e:
            return self._make_result(
                input_data,
                {
                    "problem_text": raw_text,
                    "topic": "unknown",
                    "variables": [],
                    "constraints": [],
                    "needs_clarification": True,
                    "clarification_reason": f"Parser error: {str(e)}",
                    "confidence": 0.0,
                },
                start_time=start,
                success=False,
                error=str(e),
            )
