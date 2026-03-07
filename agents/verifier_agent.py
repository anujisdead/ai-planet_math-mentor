"""
Verifier / Critic Agent — checks solution correctness, units, edge cases.
"""

import json
import time
from agents.base import Agent, AgentResult


VERIFIER_SYSTEM_PROMPT = """You are a strict math solution verifier and critic. Your job is to:
1. Check mathematical correctness of the solution
2. Verify units and domain consistency
3. Check for edge cases that were missed
4. Attempt to verify the answer by substitution or alternative method

Output ONLY valid JSON:
{
  "is_correct": true/false,
  "confidence": 0.95,
  "verification_method": "How you verified (substitution, alternative derivation, etc.)",
  "issues": ["list of issues found, empty if correct"],
  "edge_cases_checked": ["list of edge cases considered"],
  "domain_check": "Whether the answer satisfies domain constraints",
  "suggestions": "Any improvements to the solution, empty string if none",
  "needs_human_review": false,
  "review_reason": "reason for human review if needed, else empty string"
}

Rules:
- Be strict but fair — minor notation issues aren't errors
- Always try to verify by an independent method
- If you cannot confidently verify, set needs_human_review=true
- confidence 0-1, where 1 means absolutely certain
- Always output valid JSON, nothing else
"""


class VerifierAgent(Agent):
    """Verifies solution correctness and checks for issues."""

    def __init__(self):
        super().__init__(
            name="Verifier Agent",
            description="Checks correctness, units, domain, and edge cases"
        )

    def run(self, input_data: dict) -> AgentResult:
        """
        input_data: {
            "parsed_problem": dict,
            "solution": dict from SolverAgent,
            "rag_context": str
        }
        """
        start = time.time()
        parsed = input_data.get("parsed_problem", {})
        solution = input_data.get("solution", {})
        rag_context = input_data.get("rag_context", "")

        user_prompt = f"""Original Problem: {parsed.get('problem_text', '')}
Topic: {parsed.get('topic', 'unknown')}
Variables: {parsed.get('variables', [])}
Constraints: {parsed.get('constraints', [])}

--- Proposed Solution ---
Steps: {json.dumps(solution.get('steps', []), indent=2)}
Final Answer: {solution.get('final_answer', '')}
Method: {solution.get('method_used', '')}
Code Used: {solution.get('code_used', '')}
Code Output: {solution.get('code_output', '')}

--- Reference Material ---
{rag_context}

Verify this solution rigorously. Check correctness, domain, edge cases."""

        try:
            response = self.call_llm(VERIFIER_SYSTEM_PROMPT, user_prompt, temperature=0.1)

            json_str = response.strip()
            if json_str.startswith("```"):
                json_str = json_str.split("```")[1]
                if json_str.startswith("json"):
                    json_str = json_str[4:]
            json_str = json_str.strip()

            verification = json.loads(json_str)

            return self._make_result(
                {"problem": parsed.get("problem_text", "")[:100]},
                verification,
                raw=response,
                start_time=start,
            )
        except (json.JSONDecodeError, Exception) as e:
            return self._make_result(
                {"problem": parsed.get("problem_text", "")[:100]},
                {
                    "is_correct": False,
                    "confidence": 0.0,
                    "verification_method": "Failed to verify",
                    "issues": [str(e)],
                    "edge_cases_checked": [],
                    "domain_check": "Not checked",
                    "suggestions": "",
                    "needs_human_review": True,
                    "review_reason": f"Verification failed: {str(e)}",
                },
                start_time=start,
                success=False,
                error=str(e),
            )
