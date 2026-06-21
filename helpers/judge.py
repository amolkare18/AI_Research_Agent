"""
helpers/judge.py
LLM-as-judge hallucination evaluation for final reports.
"""

from __future__ import annotations

import os

from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree

from helpers.gemini import generate_gemini_text
from helpers.json_utils import parse_json_object
from helpers.logging_utils import get_logger, preview_text
from helpers.telemetry import record_judge_result
from prompts import JUDGE_PROMPT


logger = get_logger(__name__)


def _render_evidence(evidence_by_question: dict) -> str:
    blocks: list[str] = []
    for sq_id, evidence_items in evidence_by_question.items():
        if not evidence_items:
            blocks.append(f"Sub-question {sq_id}: No evidence found.")
            continue

        lines = []
        for item in evidence_items[:10]:
            snippet = item.get("snippet", "").strip()
            source_url = item.get("source_url", "").strip()
            lines.append(f"- {snippet} (source: {source_url})")
        blocks.append(f"Sub-question {sq_id}:\n" + "\n".join(lines))
    return "\n\n".join(blocks)


@traceable(name="hallucination_judge", run_type="chain")
def evaluate_hallucination(
    *,
    topic: str,
    final_report: str,
    evidence_by_question: dict,
) -> dict:
    judge_model = os.getenv("JUDGE_MODEL", "gemini-2.5-flash")
    evidence_text = _render_evidence(evidence_by_question)

    raw_text = generate_gemini_text(
        JUDGE_PROMPT.format(
            topic=topic,
            final_report=final_report,
            evidence=evidence_text,
        ),
        max_output_tokens=700,
        temperature=0.0,
        model=judge_model,
    )

    try:
        verdict = parse_json_object(raw_text)
    except Exception as exc:
        logger.exception(
            "Hallucination judge failed to parse output preview=%r",
            preview_text(raw_text, 800),
        )
        verdict = {
            "hallucination_risk": "high",
            "unsupported_claims": [],
            "citation_issues": [],
            "reason": f"Judge output could not be parsed: {exc}",
            "overall_pass": False,
        }

    if "overall_pass" not in verdict:
        verdict["overall_pass"] = verdict.get("hallucination_risk") == "low"

    run_tree = get_current_run_tree()
    if run_tree is not None:
        run_tree.add_metadata({"judge_result": verdict, "judge_model": judge_model})

    record_judge_result(verdict)
    return verdict
