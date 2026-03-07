"""
Solver Agent — solves math problems using RAG context + optional code execution.
"""

import json
import time
import traceback
from agents.base import Agent, AgentResult


SOLVER_SYSTEM_PROMPT = """You are an expert JEE math tutor and solver. Solve the given math problem step by step.

You have access to:
1. Reference material from a curated knowledge base (provided below)
2. Python/SymPy for computation (when needed)

Instructions:
- Show clear step-by-step work
- Use the reference material when relevant
- For numerical computation, write Python code blocks using SymPy
- Always provide the FINAL ANSWER clearly marked
- If you use code, show both the code and its output
- Rate your confidence in the solution (0-1)

Output ONLY valid JSON:
{
  "steps": [
    {"step_number": 1, "description": "Identify the equation type", "work": "This is a quadratic equation ax² + bx + c = 0"},
    {"step_number": 2, "description": "Apply the formula", "work": "Using x = (-b ± √(b²-4ac)) / 2a ..."}
  ],
  "final_answer": "x = 2 or x = 3",
  "code_used": "from sympy import symbols, solve; x = symbols('x'); print(solve(x**2 - 5*x + 6, x))",
  "code_output": "[2, 3]",
  "confidence": 0.95,
  "method_used": "Quadratic formula"
}

Rules:
- steps must be a list with clear progression
- final_answer must be concise and direct
- confidence 0-1 reflecting your certainty
- Always output valid JSON, nothing else
"""


class SolverAgent(Agent):
    """Solves math problems with RAG + code execution."""

    def __init__(self):
        super().__init__(
            name="Solver Agent",
            description="Solves math problems using RAG context and code execution"
        )

    def _try_execute_code(self, code: str) -> str:
        """Safely execute Python/SymPy code for computation."""
        if not code or code.strip() == "":
            return ""
        try:
            # Create a restricted execution environment
            import sympy
            import math
            safe_globals = {
                "__builtins__": {
                    "print": print, "range": range, "len": len,
                    "int": int, "float": float, "str": str,
                    "abs": abs, "round": round, "sum": sum,
                    "min": min, "max": max, "list": list,
                    "enumerate": enumerate, "zip": zip,
                    "True": True, "False": False, "None": None,
                },
                "sympy": sympy,
                "math": math,
                "symbols": sympy.symbols,
                "solve": sympy.solve,
                "simplify": sympy.simplify,
                "expand": sympy.expand,
                "factor": sympy.factor,
                "diff": sympy.diff,
                "integrate": sympy.integrate,
                "limit": sympy.limit,
                "Matrix": sympy.Matrix,
                "Rational": sympy.Rational,
                "sqrt": sympy.sqrt,
                "pi": sympy.pi,
                "oo": sympy.oo,
                "sin": sympy.sin,
                "cos": sympy.cos,
                "tan": sympy.tan,
                "log": sympy.log,
                "exp": sympy.exp,
                "factorial": sympy.factorial,
                "binomial": sympy.binomial,
            }

            # Capture print output
            import io
            import sys
            old_stdout = sys.stdout
            sys.stdout = buffer = io.StringIO()

            exec(code, safe_globals)

            sys.stdout = old_stdout
            output = buffer.getvalue()
            return output.strip() if output.strip() else "Code executed successfully (no print output)"
        except Exception as e:
            return f"Code execution error: {str(e)}"

    def run(self, input_data: dict) -> AgentResult:
        """
        input_data: {
            "parsed_problem": dict from parser,
            "routing": dict from router,
            "rag_context": str from retriever,
            "similar_solutions": str from memory (optional)
        }
        """
        start = time.time()
        parsed = input_data.get("parsed_problem", {})
        routing = input_data.get("routing", {})
        rag_context = input_data.get("rag_context", "")
        similar = input_data.get("similar_solutions", "")

        user_prompt = f"""Problem: {parsed.get('problem_text', '')}
Topic: {routing.get('topic', parsed.get('topic', 'unknown'))}
Strategy hint: {routing.get('strategy', 'Solve directly')}
Difficulty: {routing.get('difficulty', 'medium')}

--- Reference Material from Knowledge Base ---
{rag_context}

--- Similar Previously Solved Problems ---
{similar if similar else 'None available'}

Solve this problem step by step. Use Python/SymPy code for computation if needed."""

        try:
            response = self.call_llm(SOLVER_SYSTEM_PROMPT, user_prompt, temperature=0.2)

            json_str = response.strip()
            if json_str.startswith("```"):
                json_str = json_str.split("```")[1]
                if json_str.startswith("json"):
                    json_str = json_str[4:]
            json_str = json_str.strip()

            solution = json.loads(json_str)

            # Try executing code if present
            code = solution.get("code_used", "")
            if code and routing.get("needs_code_execution", False):
                code_output = self._try_execute_code(code)
                solution["code_output"] = code_output

            return self._make_result(
                {"problem": parsed.get("problem_text", "")[:100]},
                solution,
                raw=response,
                start_time=start,
            )
        except (json.JSONDecodeError, Exception) as e:
            return self._make_result(
                {"problem": parsed.get("problem_text", "")[:100]},
                {
                    "steps": [{"step_number": 1, "description": "Error", "work": str(e)}],
                    "final_answer": "Error solving problem",
                    "code_used": "",
                    "code_output": "",
                    "confidence": 0.0,
                    "method_used": "Failed",
                },
                start_time=start,
                success=False,
                error=str(e),
            )
