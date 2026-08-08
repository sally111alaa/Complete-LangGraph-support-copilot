"""
Finalizer node: produces the final_response shown to the user.

This node is deterministic (no LLM call) - it simply selects whichever
upstream output is already the best final answer for the branch taken.
"""

from app.logging_config import get_logger
from app.state import SupportState

logger = get_logger(__name__)

EMPTY_INPUT_MESSAGE = "Please enter a support question so I can help."
UNKNOWN_INTENT_MESSAGE = (
    "I'm not sure I understood your request. Could you provide a little "
    "more detail about the issue you're facing?"
)


def finalizer(state: SupportState) -> SupportState:
    logger.info("NODE=finalizer START")

    intent = state.get("intent", "unknown")
    user_input = state.get("user_input", "").strip()

    if not user_input:
        final = EMPTY_INPUT_MESSAGE
    elif intent == "unknown":
        final = UNKNOWN_INTENT_MESSAGE
    elif intent == "complex_request":
        worker_outputs = state.get("worker_outputs", [])
        final = state.get("final_response") or "\n\n".join(worker_outputs)
    else:  # simple_support
        final = state.get("draft_response", "")

    logger.info("NODE=finalizer DONE")
    logger.info("WORKFLOW=COMPLETED")

    return {
        "final_response": final,
        "logs": [f"[NODE] finalizer: final response ready ({len(final)} chars)"],
    }
