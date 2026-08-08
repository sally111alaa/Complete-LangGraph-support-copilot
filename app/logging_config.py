"""
Centralized logging configuration for the Support Copilot.

Uses Python's `logging` module (no raw prints scattered around the app).
Never log API keys or other secrets.
"""

import logging

_configured = False


def get_logger(name: str = "support_copilot") -> logging.Logger:
    global _configured

    if not _configured:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        _configured = True

    return logging.getLogger(name)
