"""
critic.py
LangGraph node: checks whether the gathered evidence is sufficient and
routes the graph toward a retry, the next sub-question, or the writer.
"""

from helpers.gemini import generate_gemini_text
from helpers.json_utils import parse_json_object
from helpers.logging_utils import get_logger, preview_text
from prompts import CRITIC_PROMPT


logger = get_logger(__name__)
CRITIC_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["pass", "fail"]},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "reason"],
}


def critic_node(state: dict) -> dict:
    idx = state["current_index"]
    sub_question = state["sub_questions"][idx]
    evidence = state["evidence"][sub_question["id"]]

    evidence_text = "\n".join(
        f"  - {e['snippet']} (source: {e['source_url']})" for e in evidence
    ) or "  - No evidence found."

    raw_text = generate_gemini_text(
        CRITIC_PROMPT.format(
            sub_question=sub_question["question"],
            evidence=evidence_text,
        ),
        max_output_tokens=500,
        temperature=0.0,
        response_schema=CRITIC_SCHEMA,
    )

    try:
        verdict_data = parse_json_object(raw_text)
    except Exception as exc:
        logger.exception(
            "Critic failed to parse Gemini output preview=%r",
            preview_text(raw_text, 800),
        )
        raise RuntimeError(
            f"Critic failed to parse Gemini output: {exc}. "
            f"Raw output preview: {preview_text(raw_text, 800)}"
        ) from exc
    verdict = verdict_data.get("verdict", "fail").strip().lower()
    reason = verdict_data.get("reason", "").strip()

    sub_question["status"] = verdict
    sub_question["critic_reason"] = reason
    state["sub_questions"][idx] = sub_question

    return state


def route_after_critic(state: dict) -> str:
    idx = state["current_index"]
    sub_question = state["sub_questions"][idx]
    verdict = sub_question.get("status", "fail")
    retries_used = state["retry_count"].get(sub_question["id"], 0)

    if verdict == "fail" and retries_used < 1:
        state["retry_count"][sub_question["id"]] = retries_used + 1
        return "retry_search"

    if idx + 1 < len(state["sub_questions"]):
        state["current_index"] = idx + 1
        return "next_search"

    return "writer"
