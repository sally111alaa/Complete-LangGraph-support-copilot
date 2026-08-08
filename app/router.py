"""Conditional routing logic used as a LangGraph conditional edge."""

from app.logging_config import get_logger
from app.state import SupportState

logger = get_logger(__name__)

SIMPLE = "simple_support"
COMPLEX = "complex_request"
UNKNOWN = "unknown"


def route_request(state: SupportState) -> list[str]:
    """
    Return the list of next node(s) to run based on classified intent.

    simple_support fans out into two parallel branches (draft + summarize).
    complex_request and unknown each route to a single node.
    """
    intent = state.get("intent", UNKNOWN)

    if intent not in (SIMPLE, COMPLEX, UNKNOWN):
        intent = UNKNOWN

    logger.info(f"ROUTER=route_request INTENT_DETECTED={intent}")

    if intent == SIMPLE:
        logger.info("ROUTER=route_request TARGET=draft_response,summarize_request (parallel)")
        return ["draft_response", "summarize_request"]
    if intent == COMPLEX:
        logger.info("ROUTER=route_request TARGET=orchestrator")
        return ["orchestrator"]

    logger.info("ROUTER=route_request TARGET=fallback")
    return ["fallback"]
