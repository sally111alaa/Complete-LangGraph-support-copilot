"""Intent classification node."""

from app.llm import get_llm
from app.logging_config import get_logger
from app.models import IntentResult
from app.state import SupportState

logger = get_logger(__name__)

CLASSIFY_PROMPT = """Classify the following customer support request into exactly one intent.

Allowed intents:
- simple_support: a single, well-defined support question that can be answered directly.
- complex_request: contains multiple distinct issues or requires several steps/topics.
- unknown: not a support request, too vague, or unrelated to support.

Request:
{cleaned_request}
"""


def classify_intent(state: SupportState) -> SupportState:
    logger.info("NODE=classify_intent START")

    cleaned_request = state.get("cleaned_request", "").strip()

    if not cleaned_request:
        # Deterministic: empty input is always unknown, no LLM call.
        logger.info("NODE=classify_intent INTENT=unknown (empty input)")
        return {
            "intent": "unknown",
            "logs": ["[NODE] classify_intent: empty input -> unknown (no LLM call)"],
        }

    llm = get_llm()
    structured_llm = llm.with_structured_output(IntentResult)
    result: IntentResult = structured_llm.invoke(
        CLASSIFY_PROMPT.format(cleaned_request=cleaned_request)
    )

    logger.info(f"NODE=classify_intent INTENT={result.intent}")

    return {
        "intent": result.intent,
        "logs": [f"[NODE] classify_intent: intent={result.intent} reason={result.reason!r}"],
    }
