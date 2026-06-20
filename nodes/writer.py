"""
writer.py
LangGraph node: takes all sub-questions + evidence and produces the final
Markdown report with inline citations and a references list.
"""

from helpers.gemini import generate_gemini_text
from prompts import WRITER_PROMPT


def writer_node(state: dict) -> dict:
    topic = state["topic"]

    research_data_parts = []
    for sq in state["sub_questions"]:
        evidence = state["evidence"][sq["id"]]
        evidence_text = "\n".join(
            f"  - {e['snippet']} (source: {e['source_url']})" for e in evidence
        ) or "  - No evidence found."
        research_data_parts.append(
            f"Sub-question: {sq['question']}\nEvidence:\n{evidence_text}"
        )
    research_data = "\n\n".join(research_data_parts)

    final_report = generate_gemini_text(
        WRITER_PROMPT.format(topic=topic, research_data=research_data),
        max_output_tokens=2000,
    )
    state["final_report"] = final_report

    return state
