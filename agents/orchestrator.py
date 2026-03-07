"""
Orchestrator — coordinates the multi-agent pipeline.

Runs: Parser → Router → (RAG + Memory) → Solver → Verifier → Explainer
Handles HITL interrupts at each stage.
"""

import json
import time
from dataclasses import dataclass, field

from agents.parser_agent import ParserAgent
from agents.router_agent import RouterAgent
from agents.solver_agent import SolverAgent
from agents.verifier_agent import VerifierAgent
from agents.explainer_agent import ExplainerAgent
from agents.base import AgentResult
from rag.retriever import retrieve, format_context
from memory.store import MemoryStore
from config import VERIFIER_CONFIDENCE_THRESHOLD


@dataclass
class PipelineResult:
    """Complete result from the agent pipeline."""
    parsed_problem: dict = field(default_factory=dict)
    routing: dict = field(default_factory=dict)
    rag_results: list = field(default_factory=list)
    rag_context: str = ""
    similar_solutions: str = ""
    solution: dict = field(default_factory=dict)
    verification: dict = field(default_factory=dict)
    explanation: dict = field(default_factory=dict)
    agent_trace: list = field(default_factory=list)
    hitl_needed: bool = False
    hitl_reason: str = ""
    hitl_stage: str = ""
    overall_confidence: float = 0.0
    total_duration_ms: float = 0


def run_pipeline(raw_text: str, input_type: str = "text",
                 memory_store: MemoryStore | None = None) -> PipelineResult:
    """
    Run the full agent pipeline on a math problem.

    Args:
        raw_text: The raw input text (from OCR, ASR, or direct input)
        input_type: "text", "image", or "audio"
        memory_store: Optional memory store for similar problem retrieval

    Returns:
        PipelineResult with all intermediate and final results
    """
    result = PipelineResult()
    pipeline_start = time.time()

    # ── 1. Parser Agent ─────────────────────────────────────────────────
    parser = ParserAgent()
    parser_result = parser.run({"raw_text": raw_text, "input_type": input_type})
    result.agent_trace.append(parser_result)
    result.parsed_problem = parser_result.output

    # Check if HITL needed (parser)
    if result.parsed_problem.get("needs_clarification", False):
        result.hitl_needed = True
        result.hitl_reason = result.parsed_problem.get(
            "clarification_reason", "Parser detected ambiguity"
        )
        result.hitl_stage = "parser"
        result.total_duration_ms = (time.time() - pipeline_start) * 1000
        return result

    # ── 2. Intent Router Agent ──────────────────────────────────────────
    router = RouterAgent()
    router_result = router.run(result.parsed_problem)
    result.agent_trace.append(router_result)
    result.routing = router_result.output

    # ── 3. RAG Retrieval ────────────────────────────────────────────────
    rag_query = result.routing.get("rag_query", result.parsed_problem.get("problem_text", ""))
    result.rag_results = retrieve(rag_query)
    result.rag_context = format_context(result.rag_results)

    # ── 4. Memory Retrieval (similar solved problems) ───────────────────
    if memory_store:
        similar = memory_store.search_similar(
            result.parsed_problem.get("problem_text", ""),
            top_k=3
        )
        if similar:
            parts = []
            for s in similar:
                parts.append(
                    f"Q: {s.get('parsed_question', 'N/A')}\n"
                    f"A: {s.get('solution', 'N/A')}\n"
                    f"Feedback: {s.get('user_feedback', 'None')}"
                )
            result.similar_solutions = "\n---\n".join(parts)

    # ── 5. Solver Agent ─────────────────────────────────────────────────
    solver = SolverAgent()
    solver_result = solver.run({
        "parsed_problem": result.parsed_problem,
        "routing": result.routing,
        "rag_context": result.rag_context,
        "similar_solutions": result.similar_solutions,
    })
    result.agent_trace.append(solver_result)
    result.solution = solver_result.output

    # ── 6. Verifier Agent ───────────────────────────────────────────────
    verifier = VerifierAgent()
    verifier_result = verifier.run({
        "parsed_problem": result.parsed_problem,
        "solution": result.solution,
        "rag_context": result.rag_context,
    })
    result.agent_trace.append(verifier_result)
    result.verification = verifier_result.output

    # Check if HITL needed (verifier)
    verifier_confidence = result.verification.get("confidence", 0)
    if (result.verification.get("needs_human_review", False) or
            verifier_confidence < VERIFIER_CONFIDENCE_THRESHOLD):
        result.hitl_needed = True
        result.hitl_reason = result.verification.get(
            "review_reason",
            f"Verifier confidence low ({verifier_confidence:.0%})"
        )
        result.hitl_stage = "verifier"
        # Continue to generate explanation even if HITL needed

    # ── 7. Explainer Agent ──────────────────────────────────────────────
    explainer = ExplainerAgent()
    explainer_result = explainer.run({
        "parsed_problem": result.parsed_problem,
        "solution": result.solution,
        "verification": result.verification,
    })
    result.agent_trace.append(explainer_result)
    result.explanation = explainer_result.output

    # ── Compute overall confidence ──────────────────────────────────────
    solver_conf = result.solution.get("confidence", 0.5)
    verifier_conf = result.verification.get("confidence", 0.5)
    result.overall_confidence = (solver_conf + verifier_conf) / 2

    result.total_duration_ms = (time.time() - pipeline_start) * 1000
    return result
