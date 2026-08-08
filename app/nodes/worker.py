"""
Worker node: processes a single subtask.

Workers are fanned out dynamically using LangGraph's Send API (one Send per
subtask, 2-3 total). Each worker only knows about its own subtask.
"""

import operator
from typing import Annotated, TypedDict

from langgraph.types import Send

from app.llm import get_llm
from app.logging_config import get_logger
from app.state import SupportState

logger = get_logger(__name__)


WORKER_PROMPT = """You are a support agent handling one specific part of a larger
customer request. Answer only the following subtask, clearly and concisely.

Subtask:
{subtask}
"""


class WorkerInput(TypedDict):
    subtask: str
    worker_id: int


def assign_workers(state: SupportState) -> list[Send]:
    """Fan-out edge: creates one Send per subtask (max 2-3)."""
    subtasks = state.get("subtasks", [])

    logger.info(f"[WORKERS] Dispatching {len(subtasks)} workers")

    return [
        Send(
            "worker",
            {
                "subtask": task,
                "worker_id": i + 1,
            },
        )
        for i, task in enumerate(subtasks)
    ]


def worker(payload: WorkerInput) -> dict:
    worker_id = payload["worker_id"]
    subtask = payload["subtask"]

    logger.info(f"[WORKER {worker_id}] Processing...")

    llm = get_llm()

    response = llm.invoke(
        WORKER_PROMPT.format(subtask=subtask)
    )

    # Gemini may return response.content as either a string
    # or a list of content blocks.
    if isinstance(response.content, str):
        output = response.content.strip()
    else:
        output = "".join(
            part.get("text", "")
            for part in response.content
            if isinstance(part, dict)
        ).strip()

    logger.info(f"[WORKER {worker_id}] Completed")

    # worker_outputs and logs both use an operator.add reducer (state.py) so
    # results from parallel worker invocations are appended, not overwritten.
    return {
        "worker_outputs": [output],
        "logs": [
            f"[WORKER {worker_id}] processed subtask: {subtask!r}"
        ],
    }