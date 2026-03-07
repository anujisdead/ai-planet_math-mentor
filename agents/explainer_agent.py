"""
Explainer / Tutor Agent — produces student-friendly, step-by-step explanation.
"""

import json
import time
from agents.base import Agent, AgentResult


EXPLAINER_SYSTEM_PROMPT = """You are a friendly, patient JEE math tutor. Your job is to explain the solution in a way a student can understand and learn from.

Create an explanation that:
1. Breaks down each step with clear reasoning (WHY, not just WHAT)
2. Highlights key concepts and formulas used
3. Points out common mistakes to avoid
4. Uses LaTeX notation for math expressions (wrap in $...$ for inline, $$...$$ for display)
5. Includes a brief summary/takeaway at the end

Output ONLY valid JSON:
{
  "explanation": "Full step-by-step explanation with LaTeX math notation...",
  "key_concepts": ["list of key concepts used"],
  "common_mistakes": ["mistakes a student might make on this type of problem"],
  "tips": ["helpful tips for similar problems"],
  "difficulty_rating": "easy|medium|hard",
  "summary": "Brief 1-2 sentence takeaway"
}

Rules:
- Write at a level appropriate for a JEE student (16-18 years old)
- Be encouraging and supportive in tone
- Use LaTeX for all math expressions
- Make the explanation detailed but not overwhelming
- Always output valid JSON, nothing else
"""


class ExplainerAgent(Agent):
    """Produces student-friendly explanations."""

    def __init__(self):
        super().__init__(
            name="Explainer Agent",
            description="Creates step-by-step student-friendly explanation"
        )

    def run(self, input_data: dict) -> AgentResult:
        """
        input_data: {
            "parsed_problem": dict,
            "solution": dict from SolverAgent,
            "verification": dict from VerifierAgent
        }
        """
        start = time.time()
        parsed = input_data.get("parsed_problem", {})
        solution = input_data.get("solution", {})
        verification = input_data.get("verification", {})

        user_prompt = f"""Problem: {parsed.get('problem_text', '')}
Topic: {parsed.get('topic', 'unknown')}

--- Solution ---
Steps: {json.dumps(solution.get('steps', []), indent=2)}
Final Answer: {solution.get('final_answer', '')}
Method: {solution.get('method_used', '')}

--- Verification Notes ---
Correct: {verification.get('is_correct', 'Unknown')}
Suggestions: {verification.get('suggestions', 'None')}

Create a clear, student-friendly explanation of this solution."""

        try:
            response = self.call_llm(EXPLAINER_SYSTEM_PROMPT, user_prompt, temperature=0.5)

            json_str = response.strip()
            if json_str.startswith("```"):
                json_str = json_str.split("```")[1]
                if json_str.startswith("json"):
                    json_str = json_str[4:]
            json_str = json_str.strip()

            explanation = json.loads(json_str)

            return self._make_result(
                {"problem": parsed.get("problem_text", "")[:100]},
                explanation,
                raw=response,
                start_time=start,
            )
        except (json.JSONDecodeError, Exception) as e:
            return self._make_result(
                {"problem": parsed.get("problem_text", "")[:100]},
                {
                    "explanation": f"Solution: {solution.get('final_answer', 'N/A')}\n\nSteps:\n" +
                                   "\n".join(f"{s.get('step_number', '?')}. {s.get('description', '')}: {s.get('work', '')}"
                                            for s in solution.get("steps", [])),
                    "key_concepts": [],
                    "common_mistakes": [],
                    "tips": [],
                    "difficulty_rating": "medium",
                    "summary": solution.get("final_answer", "See solution above"),
                },
                start_time=start,
                success=False,
                error=str(e),
            )
