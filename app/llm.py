"""
Centralized LLM initialization.

The rest of the application must import `get_llm` from this module instead
of instantiating ChatGoogleGenerativeAI directly. This keeps the provider
swappable and keeps API-key handling in a single place.
"""

import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

_llm_instance: ChatGoogleGenerativeAI | None = None


def get_llm() -> ChatGoogleGenerativeAI:
    """
    Return a cached ChatGoogleGenerativeAI instance configured from
    environment variables.

    Environment variables:
        GOOGLE_API_KEY: Gemini API key (required at call time, not import time).
        GEMINI_MODEL: Gemini model name (defaults to gemini-2.5-flash).
    """
    global _llm_instance

    if _llm_instance is None:
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY is not set. Copy .env.example to .env and "
                "add your Gemini API key before running the copilot."
            )

        _llm_instance = ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-3.6-flash"),
            temperature=0.2,
            google_api_key=api_key,
        )

    return _llm_instance
