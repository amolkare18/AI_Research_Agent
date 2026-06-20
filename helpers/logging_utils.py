"""
helpers/logging_utils.py
Shared logging helpers for structured debug output.
"""

import logging


LOGGER_NAME = "ai_research_assistant"


def get_logger(name: str | None = None) -> logging.Logger:
    return logging.getLogger(name or LOGGER_NAME)


def preview_text(text: str, limit: int = 800) -> str:
    cleaned = (text or "").strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3] + "..."
