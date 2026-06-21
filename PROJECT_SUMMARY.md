# AI Research Assistant Project Summary

## Overview
This project is a multi-agent research assistant built with LangGraph. It takes a topic, breaks it into sub-questions, searches the web, critiques evidence quality, and produces a final cited Markdown report.

## Core Flow
`Orchestrator -> Search -> Critic -> Writer`

1. **Orchestrator**: breaks the topic into 3 to 4 sub-questions.
2. **Search**: uses Tavily to gather sources and extracts useful evidence.
3. **Critic**: checks whether the evidence is strong enough and routes retries when needed.
4. **Writer**: synthesizes the final Markdown report with citations.

## What We Added

### 1) LangSmith Tracing
- Added tracing for the full research run.
- Added node-level tracing for orchestrator, search, critic, and writer.
- Traces are enabled through environment variables.

### 2) Token Usage Tracking
- Gemini responses are inspected for usage metadata.
- Token counts are aggregated per run.
- The Streamlit UI shows run telemetry for:
  - input tokens
  - output tokens
  - total tokens
  - per-call model usage

### 3) LLM-as-Judge Hallucination Check
- Added a judge step after the final report is generated.
- The judge reviews the report against the gathered evidence.
- It returns a structured verdict:
  - hallucination risk
  - unsupported claims
  - citation issues
  - reason
  - overall pass/fail

### 4) Robust Output Handling
- Gemini structured output requests now fall back more safely.
- Added retry handling for transient API errors.
- Added critic output repair/fallback logic so partial JSON does not crash the run.

## Key Files
- [`app.py`](app.py) - Streamlit entry point and run orchestration
- [`graph.py`](graph.py) - LangGraph wiring
- [`nodes/orchestrator.py`](nodes/orchestrator.py) - sub-question generation
- [`nodes/search.py`](nodes/search.py) - search and evidence extraction
- [`nodes/critic.py`](nodes/critic.py) - evidence quality check and routing
- [`nodes/writer.py`](nodes/writer.py) - final report generation
- [`helpers/gemini.py`](helpers/gemini.py) - Gemini wrapper, retries, and token usage tracking
- [`helpers/judge.py`](helpers/judge.py) - hallucination judge
- [`helpers/telemetry.py`](helpers/telemetry.py) - in-memory run telemetry
- [`prompts.py`](prompts.py) - prompt templates
- [`db.py`](db.py) - Postgres session/report persistence

## Configuration
Add these to `.env`:

```env
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-3.5-flash
JUDGE_MODEL=gemini-2.5-flash
TAVILY_API_KEY=...
DATABASE_URL=...
LANGSMITH_TRACING_V2=true
LANGSMITH_API_KEY=...
LANGSMITH_PROJECT=ai-research-assistant
```

## Install / Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Notes
- The project keeps the original research pipeline intact.
- The tracing and evaluation features were added with minimal changes.
- Token usage is best-effort from Gemini response metadata.
- The judge is currently powered by Gemini, but can be swapped later if needed.

## Current Goal
The project now supports:
- end-to-end observability
- token usage tracing
- hallucination evaluation
- safer structured-output handling
