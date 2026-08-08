"""Draft response node. Also used as-is inside the optimizer's revision context."""

from app.llm import get_llm
from app.logging_config import get_logger
from app.state import SupportState

logger = get_logger(__name__)

DRAFT_PROMPT = """You are a helpful customer support agent.

Write a clear, complete, and friendly answer to the customer's request below.
Keep it concise (a few sentences or a short numbered list).

Customer request:
{cleaned_request}
"""


def draft_response(state: SupportState) -> SupportState:
    logger.info("PARALLEL=draft_response START")

    cleaned_request = state.get("cleaned_request", "")

    llm = get_llm()
    response = llm.invoke(
        DRAFT_PROMPT.format(cleaned_request=cleaned_request)
    )

    content = response.content

    if isinstance(content, str):
        draft = content.strip()

    elif isinstance(content, list):
        parts = []

        for block in content:
            if isinstance(block, str):
                parts.append(block)

            elif isinstance(block, dict):
                text = block.get("text")
                if text:
                    parts.append(text)

        draft = "".join(parts).strip()

    else:
        draft = str(content).strip()

    logger.info("PARALLEL=draft_response DONE")

    return {
        "draft_response": draft,
        "logs": ["[NODE] draft_response: draft created"],
    }