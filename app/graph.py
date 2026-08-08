"""
Builds and compiles the Support Copilot LangGraph.

Overall shape:

    START -> preprocess_request -> classify_intent -> route_request
        simple_support -> [draft_response || summarize_request] -> merge_results
            -> evaluator -> (optimizer?) -> finalizer -> END
        complex_request -> orchestrator -> [worker x2-3] -> collect_results
            -> synthesize_answer -> finalizer -> END
        unknown -> fallback -> finalizer -> END
"""

from langgraph.graph import END, START, StateGraph

from app.logging_config import get_logger
from app.nodes.classify import classify_intent
from app.nodes.draft import draft_response
from app.nodes.evaluator import evaluation_router, evaluator
from app.nodes.finalizer import finalizer
from app.nodes.optimizer import optimizer
from app.nodes.orchestrator import orchestrator
from app.nodes.preprocess import preprocess_request
from app.nodes.summarize import summarize_request
from app.nodes.synthesizer import synthesize_answer
from app.nodes.worker import assign_workers, worker
from app.router import route_request
from app.state import SupportState

logger = get_logger(__name__)


def merge_results(state: SupportState) -> SupportState:
    """Merge node: joins the parallel draft_response and summarize_request branches."""
    logger.info("MERGE=merge_results START")
    logger.info("[MERGE] Combining outputs")
    return {"logs": ["[MERGE] draft_response and summary merged into state"]}


def collect_results(state: SupportState) -> SupportState:
    """Join point after dynamic worker fan-out, before synthesis."""
    logger.info("WORKERS=collect_results ALL_WORKERS_COMPLETED")
    return {"logs": ["[WORKERS] All workers completed"]}


def fallback(state: SupportState) -> SupportState:
    """Deterministic fallback branch for unknown intent. No LLM call."""
    logger.info("NODE=fallback START (deterministic, no LLM call)")
    return {"logs": ["[NODE] fallback: unknown intent, no LLM call made"]}


def build_graph():
    graph = StateGraph(SupportState)

    # Core sequential chain
    graph.add_node("preprocess_request", preprocess_request)
    graph.add_node("classify_intent", classify_intent)

    # Simple-support / parallel branch
    graph.add_node("draft_response", draft_response)
    graph.add_node("summarize_request", summarize_request)
    graph.add_node("merge_results", merge_results)

    # Evaluator-optimizer
    graph.add_node("evaluator", evaluator)
    graph.add_node("optimizer", optimizer)

    # Orchestrator-worker
    graph.add_node("orchestrator", orchestrator)
    graph.add_node("worker", worker)
    graph.add_node("collect_results", collect_results)
    graph.add_node("synthesize_answer", synthesize_answer)

    # Fallback + final
    graph.add_node("fallback", fallback)
    graph.add_node("finalizer", finalizer)

    # Sequential chain
    graph.add_edge(START, "preprocess_request")
    graph.add_edge("preprocess_request", "classify_intent")

    # Conditional routing (route_request returns a list of node names so the
    # simple_support case can fan out into two parallel nodes in one step).
    graph.add_conditional_edges(
        "classify_intent",
        route_request,
        ["draft_response", "summarize_request", "orchestrator", "fallback"],
    )

    # Parallel branch join
    graph.add_edge("draft_response", "merge_results")
    graph.add_edge("summarize_request", "merge_results")
    graph.add_edge("merge_results", "evaluator")

    # Evaluator-optimizer loop (max one revision)
    graph.add_conditional_edges(
        "evaluator",
        evaluation_router,
        {"optimizer": "optimizer", "finalizer": "finalizer"},
    )
    graph.add_edge("optimizer", "finalizer")

    # Orchestrator-worker fan-out/fan-in
    graph.add_conditional_edges("orchestrator", assign_workers, ["worker"])
    graph.add_edge("worker", "collect_results")
    graph.add_edge("collect_results", "synthesize_answer")
    graph.add_edge("synthesize_answer", "finalizer")

    # Fallback path
    graph.add_edge("fallback", "finalizer")

    # End
    graph.add_edge("finalizer", END)

    return graph.compile()
