"""Synthesizer node: combines worker outputs into one coherent answer."""

from app.llm import get_llm
from app.logging_config import get_logger
from app.state import SupportState

logger = get_logger(__name__)

SYNTHESIZE_PROMPT = """Combine the following individual support answers into one
coherent, well-organized response for the customer. Keep it concise and avoid
repeating information.

Individual answers:
{worker_outputs}
"""


def synthesize_answer(state: SupportState) -> SupportState:
    logger.info("[SYNTHESIZER] Combining worker outputs")

    worker_outputs = state.get("worker_outputs", [])
    joined = "\n\n".join(f"- {o}" for o in worker_outputs)

    llm = get_llm()
    response = llm.invoke(SYNTHESIZE_PROMPT.format(worker_outputs=joined))
    synthesized = response.content.strip()

    logger.info("NODE=synthesize_answer DONE")

    return {
        "final_response": synthesized,
        "logs": ["[SYNTHESIZER] worker outputs combined"],
    }
