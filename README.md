# AI Research Assistant (Multi-Agent, LangGraph)

A multi-agent research pipeline: an **Orchestrator** agent breaks a topic into sub-questions,
a **Search** agent gathers evidence via web search, a **Critic** agent checks evidence quality
(with one retry loop), and a **Writer** agent compiles a cited Markdown report.

## Architecture

```
Orchestrator -> Search -> Critic -> (retry Search | next Search | Writer) -> END
```

Sub-questions and evidence are kept in LangGraph's in-memory state during a run.
Only the **session metadata** and **final report** are persisted, to Postgres (Supabase).

## Setup

1. Clone/copy this folder.
2. Create a virtual environment and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and fill in:
   - `GEMINI_API_KEY` - from Google AI Studio / Gemini API
   - `GEMINI_MODEL` - optional, defaults to `gemini-3.5-flash`
   - `JUDGE_MODEL` - optional, defaults to `gemini-2.5-flash`
   - `TAVILY_API_KEY` - from tavily.com (free tier: 1000 searches/month)
   - `DATABASE_URL` - from your Supabase project (Settings -> Database -> Connection string). If the password contains reserved characters like `@`, URL-encode them first.
   - `LANGSMITH_TRACING_V2`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` - enable LangSmith tracing
4. Run locally:
   ```bash
   streamlit run app.py
   ```

## Observability

- Every run is traced in LangSmith when tracing is enabled.
- Gemini token usage is collected per call and shown in the Streamlit UI.
- A hallucination judge reviews the final report against the gathered evidence and returns a structured verdict.

## Deployment

Deploy on **Streamlit Community Cloud** or **Hugging Face Spaces** (both free).
Set the environment variables above as secrets in the platform's dashboard
(do not commit `.env`).

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI |
| `graph.py` | LangGraph state schema + node/edge wiring |
| `orchestrator.py` | Sub-question generation node |
| `search.py` | Tavily search + evidence extraction node |
| `critic.py` | Evidence quality check node + routing logic |
| `writer.py` | Final report synthesis node |
| `db.py` | Postgres (Supabase) connection + session/report helpers |
| `prompts.py` | All agent prompts |
