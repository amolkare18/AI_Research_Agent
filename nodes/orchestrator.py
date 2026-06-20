"""
orchestrator.py
LangGraph node: takes the topic and breaks it into sub-questions with Gemini.
"""

from helpers.gemini import generate_gemini_text
from helpers.json_utils import parse_json_array
from helpers.logging_utils import get_logger, preview_text
from prompts import ORCHESTRATOR_PROMPT


logger = get_logger(__name__)
ORCHESTRATOR_SCHEMA = {
    "type": "array",
    "items": {"type": "string"},
}


def orchestrator_node(state: dict) -> dict:
    topic = state["topic"]

    raw_text = generate_gemini_text(
        ORCHESTRATOR_PROMPT.format(topic=topic),
        max_output_tokens=500,
        temperature=0.0,
        response_schema=ORCHESTRATOR_SCHEMA,
    )

    try:
        questions = parse_json_array(raw_text)
    except Exception as exc:
        logger.exception(
            "Orchestrator failed to parse Gemini output preview=%r",
            preview_text(raw_text, 800),
        )
        raise RuntimeError(
            f"Orchestrator failed to parse Gemini output: {exc}. "
            f"Raw output preview: {preview_text(raw_text, 800)}"
        ) from exc

    sub_questions = [
        {"id": i, "question": q, "status": "pending"}
        for i, q in enumerate(questions)
    ]

    state["sub_questions"] = sub_questions
    state["current_index"] = 0
    state["retry_count"] = {sq["id"]: 0 for sq in sub_questions}
    state["evidence"] = {sq["id"]: [] for sq in sub_questions}

    return state
