"""
Intent Router Agent — classifies problem type and determines solving strategy.
"""

import json
import time
from agents.base import Agent, AgentResult


ROUTER_SYSTEM_PROMPT = """You are a math problem router. Given a parsed math problem, you must:
1. Confirm or refine the topic classification
2. Identify the specific problem sub-type
3. Determine the best solving strategy
4. Decide what tools/approaches to use

Output ONLY valid JSON:
{
  "topic": "algebra|probability|calculus|linear_algebra|trigonometry",
  "sub_type": "e.g., quadratic_equation, bayes_theorem, derivative, matrix_inverse",
  "strategy": "Brief description of solving approach",
  "needs_code_execution": true/false,
  "needs_rag": true/false,
  "difficulty": "easy|medium|hard",
  "rag_query": "optimized search query for retrieving relevant formulas/templates"
}

Rules:
- needs_code_execution should be true for numerical computations, solving equations, matrix operations
- needs_rag should be true when formulas, templates, or reference material would help
- rag_query should be an optimized search string for finding relevant knowledge base content
- Always output valid JSON, nothing else
"""


class RouterAgent(Agent):
    """Routes problems to the right solving strategy."""

    def __init__(self):
        super().__init__(
            name="Intent Router Agent",
            description="Classifies problem and determines solving strategy"
        )

    def run(self, input_data: dict) -> AgentResult:
        """
        input_data: parsed problem dict from ParserAgent
        """
        start = time.time()

        user_prompt = f"""Parsed math problem:
{json.dumps(input_data, indent=2)}

Classify this problem and determine the best solving strategy."""

        try:
            response = self.call_llm(ROUTER_SYSTEM_PROMPT, user_prompt)

            json_str = response.strip()
            if json_str.startswith("```"):
                json_str = json_str.split("```")[1]
                if json_str.startswith("json"):
                    json_str = json_str[4:]
            json_str = json_str.strip()

            routing = json.loads(json_str)

            return self._make_result(
                input_data, routing, raw=response, start_time=start
            )
        except (json.JSONDecodeError, Exception) as e:
            return self._make_result(
                input_data,
                {
                    "topic": input_data.get("topic", "unknown"),
                    "sub_type": "general",
                    "strategy": "Direct LLM solving",
                    "needs_code_execution": True,
                    "needs_rag": True,
                    "difficulty": "medium",
                    "rag_query": input_data.get("problem_text", ""),
                },
                start_time=start,
                success=False,
                error=str(e),
            )
