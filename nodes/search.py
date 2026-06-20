"""
search.py
LangGraph node: runs a Tavily search for the current sub-question,
then asks Gemini to extract/summarize relevant snippets + sources.
"""

import os

from helpers.gemini import generate_gemini_text
from helpers.json_utils import parse_json_array
from helpers.logging_utils import get_logger, preview_text
from tavily import TavilyClient
from prompts import SEARCH_SUMMARY_PROMPT

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
logger = get_logger(__name__)
SEARCH_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "snippet": {"type": "string"},
            "source_url": {"type": "string"},
        },
        "required": ["snippet", "source_url"],
    },
}


def search_node(state: dict) -> dict:
    idx = state["current_index"]
    sub_question = state["sub_questions"][idx]
    question_text = sub_question["question"]

    # 1. Run web search via Tavily
    search_results = tavily.search(query=question_text, max_results=5)
    raw_results = "\n\n".join(
        f"URL: {r['url']}\nContent: {r['content']}"
        for r in search_results.get("results", [])
    )

    if not raw_results:
        # No results at all — leave evidence empty, critic will flag it
        return state

    # 2. Ask Gemini to extract relevant, cited snippets
    raw_text = generate_gemini_text(
        SEARCH_SUMMARY_PROMPT.format(
            sub_question=question_text,
            raw_results=raw_results,
        ),
        max_output_tokens=800,
        temperature=0.0,
        response_schema=SEARCH_SCHEMA,
    )

    try:
        extracted = parse_json_array(raw_text)
    except Exception as exc:
        logger.exception(
            "Search failed to parse Gemini output preview=%r",
            preview_text(raw_text, 800),
        )
        raise RuntimeError(
            f"Search failed to parse Gemini output: {exc}. "
            f"Raw output preview: {preview_text(raw_text, 800)}"
        ) from exc
    if extracted and isinstance(extracted[0], str):
        extracted = [
            {"snippet": item, "source_url": ""}
            for item in extracted
        ]

    # 3. Append new evidence (for retries, this adds to existing evidence rather than replacing)
    state["evidence"][sub_question["id"]].extend(extracted)

    return state
