"""
helpers/json_utils.py
Best-effort recovery for structured model output.
"""

import json
import re

from helpers.logging_utils import get_logger, preview_text


logger = get_logger(__name__)


def _strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _find_balanced(text: str, open_char: str, close_char: str) -> str:
    start = text.find(open_char)
    if start == -1:
        return ""

    depth = 0
    in_string = False
    escape = False

    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == open_char:
            depth += 1
        elif ch == close_char:
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]

    return ""


def parse_json_array(raw_text: str) -> list:
    cleaned = _strip_code_fences(raw_text)

    try:
        value = json.loads(cleaned)
        if isinstance(value, list):
            return value
    except json.JSONDecodeError:
        pass

    bracketed = _find_balanced(cleaned, "[", "]")
    if bracketed:
        value = json.loads(bracketed)
        if isinstance(value, list):
            return value

    lines = [
        re.sub(r"^[-*]\s*", "", line).strip()
        for line in cleaned.splitlines()
        if line.strip()
    ]
    lines = [line.strip('"').strip("'") for line in lines if line]
    if lines:
        logger.warning(
            "Recovered JSON array from plain text preview=%r",
            preview_text(cleaned, 300),
        )
        return lines

    logger.error("Unable to parse JSON array preview=%r", preview_text(cleaned, 500))
    raise json.JSONDecodeError("Unable to parse JSON array", raw_text, 0)


def parse_json_object(raw_text: str) -> dict:
    cleaned = _strip_code_fences(raw_text)

    try:
        value = json.loads(cleaned)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass

    bracketed = _find_balanced(cleaned, "{", "}")
    if bracketed:
        value = json.loads(bracketed)
        if isinstance(value, dict):
            return value

    logger.error("Unable to parse JSON object preview=%r", preview_text(cleaned, 500))
    raise json.JSONDecodeError("Unable to parse JSON object", raw_text, 0)
