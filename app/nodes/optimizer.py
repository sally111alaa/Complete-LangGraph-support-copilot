"""Optimizer node: revises the draft response once, using evaluator feedback."""

from app.llm import get_llm
from app.logging_config import get_logger
from app.state import SupportState

logger = get_logger(__name__)

OPTIMIZE_PROMPT = """Improve the draft support response using the evaluator feedback below.
Keep it concise, clear, and make sure it fully addresses the original request.

Original request:
{cleaned_request}

Draft response:
{draft_response}

Evaluator feedback:
{feedback}

Return only the improved response.
"""


def optimizer(state: SupportState) -> SupportState:
    logger.info("NODE=optimizer START")
    logger.info("[OPTIMIZER] Revising response")

    cleaned_request = state.get("cleaned_request", "")
    draft_response = state.get("draft_response", "")
    feedback = state.get("evaluation", {}).get("feedback", "")
    attempts = state.get("optimization_attempts", 0)

    llm = get_llm()
    response = llm.invoke(
        OPTIMIZE_PROMPT.format(
            cleaned_request=cleaned_request,
            draft_response=draft_response,
            feedback=feedback,
        )
    )
    revised = response.content.strip()

    logger.info("[OPTIMIZER] Revision completed")

    return {
        "draft_response": revised,
        "optimization_attempts": attempts + 1,
        "logs": ["[OPTIMIZER] response revised (attempt 1)"],
    }
