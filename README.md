# Band Text2SQL — Multi-Agent Analytics

A Band-based multi-agent Text2SQL system for the Band of Agents Hackathon.
Four specialized agents collaborate to turn a natural-language question into a
validated SQL query, a chart, and an executive summary:

```
UserQuery
  -> Query Orchestrator   (intent + normalize + table/column selection, 1 LLM call)
  -> SQL Engineer         (generate + validate + execute, 1 LLM call)
  -> Reviewer             (deterministic checks; LLM only if ambiguous)
       -> (revision) SQL Engineer -> Reviewer   [max one revision per session]
  -> Reporting Agent      (deterministic chart + 1 summary LLM call)
  -> FinalReport
```

Budget: 3 LLM calls on the happy path, 4 with a revision.

## Project layout

```
text2sql_band/
├── app.py                  # Gradio UI (local demo path)
├── config.py               # settings, providers, model names, Band room config
├── agents/
│   ├── base.py             # BaseAgent (telemetry, LLM, context)
│   ├── orchestrator.py     # Query Orchestrator
│   ├── sql_engineer.py     # SQL Engineer (+ revision)
│   ├── reviewer.py         # Insights & Compliance Reviewer
│   └── reporting.py        # Visualization & Reporting
├── pipeline/
│   ├── models.py           # Pydantic message contracts
│   ├── session_context.py  # shared per-session context store
│   └── session_runner.py   # sequences the 4 agents (USE_BAND=false path)
├── core/
│   ├── database.py  cache.py  llm_router.py  parsers.py  validators.py
└── models/
    └── state.py
```

## Setup

1. Python 3.11+ and a virtual environment:
   ```
   python -m venv venv && source venv/bin/activate
   pip install -r requirements.txt
   ```

2. Local SQL model via Ollama (the only model you must download):
   ```
   # install Ollama from ollama.com
   ollama pull qwen2.5-coder:7b
   ollama serve
   ```

3. Cloud models (no download): get a Groq API key at console.groq.com for the
   Orchestrator, Reviewer, and Reporting agents.

4. Copy `.env.example` to `.env` and fill in `GROQ_API_KEY`. Put a SQLite file
   (e.g. the Chinook sample DB) somewhere and set `DB_PATH` or just upload it in
   the UI.

## Run (local demo)

```
python app.py
```

Open http://localhost:7860, upload a SQLite database, ask a question, and watch
the agent collaboration timeline, SQL, results, chart, and report.

## Band integration

`SessionRunner` is the local sequencing path (`USE_BAND=false`). The Band SDK
transport (registering the four agents as remote Band agents that coordinate in
a shared room via @mention handoffs) is added separately and documented in
`BAND_INTEGRATION.md`. The agent business logic is unchanged either way.

## Models summary

| Agent | Default model | Where it runs |
| --- | --- | --- |
| Orchestrator | groq/llama-3.1-8b-instant | Groq (free) |
| SQL Engineer | qwen2.5-coder:7b | Local (Ollama) |
| Reviewer | groq/llama-3.1-8b-instant | Groq (free) |
| Reporting | groq/llama-3.1-8b-instant | Groq (free) |

Switch any agent to local or cloud by editing the provider fields in
`config.py` / `.env`.
