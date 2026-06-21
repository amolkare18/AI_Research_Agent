"""
critic.py
LangGraph node: checks whether the gathered evidence is sufficient and
routes the graph toward a retry, the next sub-question, or the writer.
"""

import re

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


def _repair_verdict(raw_text: str, sub_question: str, evidence_text: str) -> dict:
    repair_prompt = (
        "Convert the following critic output into a single JSON object with exactly "
        '`verdict` and `reason`. Return ONLY valid JSON, no markdown, no code fences.\n\n'
        f"Sub-question: {sub_question}\n\n"
        f"Evidence:\n{evidence_text}\n\n"
        f"Raw critic output:\n{raw_text}"
    )
    repaired_text = generate_gemini_text(
        repair_prompt,
        max_output_tokens=120,
        temperature=0.0,
    )
    return parse_json_object(repaired_text)


def _fallback_verdict(raw_text: str) -> dict:
    verdict_match = re.search(r'"verdict"\s*:\s*"(pass|fail)"', raw_text, flags=re.IGNORECASE)
    reason_match = re.search(r'"reason"\s*:\s*"(.*)', raw_text, flags=re.IGNORECASE | re.DOTALL)

    verdict = verdict_match.group(1).lower() if verdict_match else "fail"
    reason = ""
    if reason_match:
        reason = reason_match.group(1).strip()
        reason = reason.removesuffix("```").rstrip('"}').strip()
    if not reason:
        reason = preview_text(raw_text, 200)

    return {"verdict": verdict, "reason": reason}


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
        logger.warning(
            "Critic failed to parse Gemini output preview=%r; attempting repair",
            preview_text(raw_text, 800),
        )
        try:
            verdict_data = _repair_verdict(raw_text, sub_question["question"], evidence_text)
        except Exception as repair_exc:
            logger.warning(
                "Critic repair failed preview=%r; using text fallback",
                preview_text(raw_text, 800),
            )
            verdict_data = _fallback_verdict(raw_text)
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
