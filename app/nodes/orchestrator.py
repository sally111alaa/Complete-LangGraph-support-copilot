"""Orchestrator node: splits a complex request into 2-3 subtasks."""

from app.llm import get_llm
from app.logging_config import get_logger
from app.models import SubtaskList
from app.state import SupportState

logger = get_logger(__name__)

MAX_SUBTASKS = 3

DECOMPOSE_PROMPT = """The following customer request contains multiple issues.

Break it down into 2 to 3 concise, self-contained subtasks that together
cover everything the customer needs help with. Each subtask should be
answerable on its own.

Request:
{cleaned_request}
"""


def orchestrator(state: SupportState) -> SupportState:
    logger.info("NODE=orchestrator START")
    logger.info("[ORCHESTRATOR] Complex request detected")

    cleaned_request = state.get("cleaned_request", "")

    llm = get_llm()
    structured_llm = llm.with_structured_output(SubtaskList)
    result: SubtaskList = structured_llm.invoke(
        DECOMPOSE_PROMPT.format(cleaned_request=cleaned_request)
    )

    subtasks = result.subtasks[:MAX_SUBTASKS]
    if len(subtasks) < 2:
        # Deterministic safety net: ensure at least one subtask exists.
        subtasks = subtasks or [cleaned_request]

    logger.info(f"[ORCHESTRATOR] Created {len(subtasks)} subtasks")

    return {"subtasks": subtasks, "logs": [f"[ORCHESTRATOR] subtasks={subtasks}"]}
