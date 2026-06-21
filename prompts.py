"""
prompts.py
All agent prompts centralized here for easy tuning.
"""

ORCHESTRATOR_PROMPT = """You are a research orchestrator. Given a topic, break it down into
3 to 4 distinct, non-overlapping sub-questions that together give a comprehensive
understanding of the topic.

Topic: {topic}

Return ONLY a JSON array of strings, no preamble, no markdown formatting. Example:
["sub-question 1", "sub-question 2", "sub-question 3"]
"""

SEARCH_SUMMARY_PROMPT = """You are a research search agent. You were given the following
sub-question and a set of raw search results. Extract and summarize ONLY the information
relevant to the sub-question. For each distinct piece of information, note the source URL.

Sub-question: {sub_question}

Raw search results:
{raw_results}

Return ONLY a JSON array of objects, no preamble, no markdown formatting. Each object must have
"snippet" (a 1-3 sentence factual summary) and "source_url". Example:
[{{"snippet": "...", "source_url": "https://..."}}]
"""

CRITIC_PROMPT = """You are a fact-checking critic agent. You are given a sub-question and the
evidence gathered for it. Judge whether the evidence is sufficient to confidently answer the
sub-question. Evidence is considered WEAK if: there is only one source, sources are vague,
sources are missing concrete facts, or sources contradict each other without resolution.

Sub-question: {sub_question}

Evidence:
{evidence}

Return ONLY a JSON object, no preamble, no markdown formatting. Format:
{{"verdict": "pass" or "fail", "reason": "short explanation"}}
"""

JUDGE_PROMPT = """You are a strict hallucination judge for a research report.
Your job is to inspect the final report against the supplied evidence and identify unsupported
claims, citation mismatches, and invented or overstated statements.

Topic: {topic}

Final report:
{final_report}

Evidence:
{evidence}

Return ONLY a JSON object, no markdown, no code fences, no commentary.
Use this format:
{{
  "hallucination_risk": "low" or "medium" or "high",
  "unsupported_claims": ["..."],
  "citation_issues": ["..."],
  "reason": "short explanation",
  "overall_pass": true or false
}}
"""

WRITER_PROMPT = """You are a research report writer. You are given a topic and a list of
sub-questions, each with verified evidence (snippets + source URLs). Write a well-structured
research report in Markdown with the following format:

- A title (# heading)
- A short introduction (2-3 sentences)
- One section per sub-question (## heading), synthesizing the evidence into clear prose.
  Every factual claim must be followed by an inline citation like [1], [2] referencing the
  numbered source list at the end.
- A "## References" section at the end, listing all unique source URLs, numbered.
- A short "## Conclusion" section.

Topic: {topic}

Sub-questions and evidence:
{research_data}

Return ONLY the Markdown report, no preamble, no code fences.
"""
