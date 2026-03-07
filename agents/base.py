"""
Base Agent class with LLM call helper and trace logging.
"""

import time
from dataclasses import dataclass, field
from openai import OpenAI
from config import OPENAI_API_KEY, LLM_MODEL


client = OpenAI(api_key=OPENAI_API_KEY)


@dataclass
class AgentResult:
    """Result from an agent run."""
    agent_name: str
    input_summary: str
    output: dict
    raw_response: str = ""
    duration_ms: float = 0
    success: bool = True
    error: str = ""


class Agent:
    """Base class for all agents."""

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description

    def call_llm(self, system_prompt: str, user_prompt: str, temperature: float = 0.3) -> str:
        """Make an LLM call using OpenAI in JSON mode."""
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=4096,
            response_format={"type": "json_object"},
        )
        return response.choices[0].message.content

    def run(self, input_data: dict) -> AgentResult:
        """Override in subclass."""
        raise NotImplementedError

    def _make_result(self, input_data: dict, output: dict, raw: str = "",
                     start_time: float = 0, success: bool = True, error: str = "") -> AgentResult:
        """Helper to build a result object."""
        duration = (time.time() - start_time) * 1000 if start_time else 0
        return AgentResult(
            agent_name=self.name,
            input_summary=str(input_data)[:200],
            output=output,
            raw_response=raw,
            duration_ms=duration,
            success=success,
            error=error,
        )
