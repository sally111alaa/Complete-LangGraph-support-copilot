"""Summarization node. Runs in parallel with draft_response."""

from app.llm import get_llm
from app.logging_config import get_logger
from app.state import SupportState

logger = get_logger(__name__)

SUMMARIZE_PROMPT = """Summarize the following customer support request in one short sentence.

Request:
{cleaned_request}
"""


def summarize_request(state: SupportState) -> SupportState:
    logger.info("PARALLEL=summarize_request START")

    cleaned_request = state.get("cleaned_request", "")

    llm = get_llm()
    response = llm.invoke(
        SUMMARIZE_PROMPT.format(cleaned_request=cleaned_request)
    )

    # Gemini may return content as a string or a list of content blocks.
    content = response.content

    if isinstance(content, str):
        summary = content.strip()

    elif isinstance(content, list):
        parts = []

        for block in content:
            if isinstance(block, str):
                parts.append(block)

            elif isinstance(block, dict):
                text = block.get("text")
                if text:
                    parts.append(text)

        summary = "".join(parts).strip()

    else:
        summary = str(content).strip()

    logger.info("PARALLEL=summarize_request DONE")

    return {
        "summary": summary,
        "logs": ["[NODE] summarize_request: summary created"],
    }