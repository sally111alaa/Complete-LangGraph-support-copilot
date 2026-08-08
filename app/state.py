"""
Shared state definition for the Support Copilot graph.

All nodes read from and write to this single TypedDict. Keeping the state
in one place makes the data flow between nodes easy to follow.
"""

import operator
from typing import Annotated, TypedDict


class SupportState(TypedDict, total=False):
    # --- input / preprocessing ---
    user_input: str
    cleaned_request: str

    # --- classification / routing ---
    intent: str  # simple_support | complex_request | unknown
    route_reason: str

    # --- simple-support / parallel branch ---
    draft_response: str
    summary: str

    # --- evaluator-optimizer ---
    evaluation: dict
    revision_needed: bool
    optimization_attempts: int

    # --- orchestrator-worker ---
    subtasks: list[str]
    # Reducer required: multiple workers write this key concurrently.
    worker_outputs: Annotated[list[str], operator.add]

    # --- output ---
    final_response: str

    # --- observability ---
    # Reducer required: parallel branches (draft/summarize) both append logs.
    logs: Annotated[list[str], operator.add]
