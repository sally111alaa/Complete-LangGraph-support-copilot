"""Preprocessing node: cleans and normalizes the raw user request."""

from app.llm import get_llm
from app.logging_config import get_logger
from app.state import SupportState

logger = get_logger(__name__)

CLEAN_REQUEST_PROMPT = """You clean up a customer support request for internal processing.

Rules:

- Fix obvious typos and remove filler words.
- Preserve the user's original meaning and intent exactly.
- Do not answer the request, only rewrite it clearly and concisely.
- Return only the cleaned request text, nothing else.

User request:
{user_input}
"""


def preprocess_request(state: SupportState) -> SupportState:
    logger.info("NODE=preprocess_request START")

    user_input = state.get("user_input", "").strip()

    if not user_input:
        # Deterministic short-circuit: no LLM call for empty input.
        logger.info("NODE=preprocess_request EMPTY_INPUT")
        return {
            "cleaned_request": "",
            "logs": ["[NODE] preprocess_request: empty input, skipped LLM call"],
        }

    llm = get_llm()
    prompt = CLEAN_REQUEST_PROMPT.format(user_input=user_input)
    response = llm.invoke(prompt)

    # Gemini can return content as either a string or a list of content blocks.
    content = response.content

    if isinstance(content, str):
        cleaned = content.strip()
    elif isinstance(content, list):
        cleaned = "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict)
        ).strip()
    else:
        cleaned = str(content).strip()

    logger.info("NODE=preprocess_request DONE")

    return {
        "cleaned_request": cleaned,
        "logs": [f"[NODE] preprocess_request: cleaned request -> {cleaned!r}"],
    }