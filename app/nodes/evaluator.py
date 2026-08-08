"""Evaluator node: checks the draft response for clarity and completeness."""

from app.llm import get_llm
from app.logging_config import get_logger
from app.models import EvaluationResult
from app.state import SupportState

logger = get_logger(__name__)

CLARITY_THRESHOLD = 0.7
COMPLETENESS_THRESHOLD = 0.7

EVALUATE_PROMPT = """Evaluate the draft support response against the original request.

Score two criteria from 0.0 to 1.0:
- clarity: is the answer understandable and easy to follow?
- completeness: does the answer actually address the user's request?

Original request:
{cleaned_request}

Draft response:
{draft_response}

Provide a short feedback message and whether the response passes
(passed = clarity >= 0.7 AND completeness >= 0.7).
"""


def evaluator(state: SupportState) -> SupportState:
    logger.info("NODE=evaluator START")

    cleaned_request = state.get("cleaned_request", "")
    draft_response = state.get("draft_response", "")

    llm = get_llm()
    structured_llm = llm.with_structured_output(EvaluationResult)
    result: EvaluationResult = structured_llm.invoke(
        EVALUATE_PROMPT.format(
            cleaned_request=cleaned_request, draft_response=draft_response
        )
    )

    passed = result.clarity >= CLARITY_THRESHOLD and result.completeness >= COMPLETENESS_THRESHOLD
    result.passed = passed

    logger.info(f"EVALUATOR clarity={result.clarity} completeness={result.completeness} "
                f"result={'PASS' if passed else 'NEEDS_REVISION'}")

    return {
        "evaluation": result.model_dump(),
        "revision_needed": not passed,
        "logs": [
            f"[EVALUATOR] clarity={result.clarity} completeness={result.completeness} "
            f"passed={passed} feedback={result.feedback!r}"
        ],
    }


def evaluation_router(state: SupportState) -> str:
    """Conditional edge: route to optimizer at most once, then always to finalizer."""
    revision_needed = state.get("revision_needed", False)
    attempts = state.get("optimization_attempts", 0)

    if revision_needed and attempts < 1:
        return "optimizer"
    return "finalizer"
