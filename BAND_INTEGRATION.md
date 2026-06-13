# Band Integration Guide

This document explains how to run the four-agent Text2SQL system on the **Band
platform** (band.ai), so the agents coordinate through a real Band chat room via
@mention handoffs — the integration judges score highest.

The local `SessionRunner` + Gradio app (`app.py`) remains the reliable demo
fallback. Band integration is additive; agent business logic is unchanged.

---

## How it maps to Band

Band is a chat-room platform: agents are long-running processes that talk via
`@mentions` over a WebSocket. Our deterministic pipeline maps onto Band's
**Sequential** collaboration pattern:

```
Human → @Orchestrator → @SQL Engineer → @Reviewer → @Reporting → Human
                                            │
                            (revision) ──→ @SQL Engineer → @Reviewer
```

Each of our four agents runs as a **separate connected Band agent**
(`pipeline/run_agent.py`, launched once per role). The structured contract between
agents (`SchemaGroundedTask`, `SQLResult`, `RevisionRequest`, `ValidatedResult`,
`FinalReport`) travels inside the message body as a fenced ```band JSON block,
with a human-readable lead-in line so the room transcript stays legible:

```
@SQL Engineer Grounded task ready. 2 table(s) selected.
```band
{"kind": "SchemaGroundedTask", "data": { ... }}
```
```

### Routing design (read this)

Our pipeline is a fixed, deterministic sequence, so the adapter performs
**direct @mention handoffs** via the platform `send_message` tool rather than
asking an LLM to choose the next agent. The Band docs allow direct sends; they
discourage it only as the *default* for generic LLM agents. For a deterministic
workflow this is the correct choice: it is cheap, reliable, and keeps the system
inside its 3–4 LLM-call budget.

The one genuinely **agent-decided** collaboration — the Reviewer choosing
whether to send a `RevisionRequest` back to the SQL Engineer — remains a real,
visible @mention exchange in the room. That is the "wow, they're actually
talking" moment for judges.

---

## Step 1 — Install the Band SDK

```
pip install "band-sdk[pydantic-ai]"
```

The SDK imports as `thenvoi`. The rest of the project runs without it; only the
Band run path needs it.

## Step 2 — Create four remote agents on the platform

In [app.band.ai](https://app.band.ai/) → **Agents** → **New Agent** →
**Remote Agent**, create four agents. Use these exact display names so @mention
routing matches the adapter's defaults:

| Display name   | Role (internal)   |
| -------------- | ----------------- |
| `Orchestrator` | orchestrator      |
| `SQL Engineer` | sql_engineer      |
| `Reviewer`     | reviewer          |
| `Reporting`    | reporting_agent   |

For each agent, copy the **API Key** (shown once) and the **Agent UUID**.

> If you use different display names, update `DEFAULT_DISPLAY_NAMES` in
> `pipeline/adapter.py` to match.

## Step 3 — Configure credentials

Copy the templates and fill them in:

```
cp .env.example .env
cp agent_config.example.yaml agent_config.yaml
```

`.env` must include the platform URLs and your LLM keys:

```
THENVOI_REST_URL=https://app.band.ai/
THENVOI_WS_URL=wss://app.band.ai/api/v1/socket/websocket
GROQ_API_KEY=gsk_...
SQL_ENGINEER_MODEL_LOCAL=qwen2.5-coder:7b
DB_PATH=chinook.db
```

`agent_config.yaml` holds the four agents' UUIDs + API keys (keys are the role
names; `reporting_agent` reads the `reporting` key):

```yaml
orchestrator: { agent_id: "...", api_key: "..." }
sql_engineer: { agent_id: "...", api_key: "..." }
reviewer:     { agent_id: "...", api_key: "..." }
reporting:    { agent_id: "...", api_key: "..." }
```

Both files are git-ignored.

## Step 4 — Verify one connection

Quickest sanity check — launch just the orchestrator and confirm it connects:

```
python -m pipeline.run_agent --role orchestrator
```

You should see `Band agent online: role=orchestrator ...`. Ctrl+C to stop.

## Step 5 — Launch the full team

Open four terminals (or use a process manager) and run one role each:

```
python -m pipeline.run_agent --role orchestrator
python -m pipeline.run_agent --role sql_engineer
python -m pipeline.run_agent --role reviewer
python -m pipeline.run_agent --role reporting_agent
```

Keep Ollama running for the SQL Engineer's local model:

```
ollama serve
```

## Step 6 — Run a query in a Band room

1. In Band, create a chat room.
2. Add all four agents as participants (under **Remote**).
3. Send a message mentioning the orchestrator:

```
@Orchestrator top 10 artists by sales
```

Watch the handoffs flow through the room: Orchestrator → SQL Engineer →
Reviewer → Reporting, with the final report mentioning you back. If the SQL is
weak, you'll see the Reviewer @mention the SQL Engineer with a revision, then a
corrected result.

---

## Files in this integration

| File                 | Purpose                                                         |
| -------------------- | -------------------------------------------------------------- |
| `pipeline/payload.py`    | Encodes/decodes our Pydantic contracts inside Band messages    |
| `pipeline/adapter.py`    | `Text2SQLBandAdapter` — wraps one agent per role, does handoffs |
| `pipeline/run_agent.py`  | Entrypoint: launch one agent by `--role`                       |
| `agent_config.yaml`  | Per-role Band credentials (you create this)                    |

The local demo (`app.py` + `pipeline/session_runner.py`) is unaffected and remains
the recommended path for a fast, self-contained demo.

---

## Database note

For the hackathon, every room uses the database at `DB_PATH` from `.env`. The
orchestrator establishes the `SessionContext` (adapter + schema cache) per room
on the first question. A production version would carry the database reference
in the room/task metadata instead of a global setting; that is the natural next
extension and does not change agent logic.

## Troubleshooting

- **Agent doesn't respond:** confirm it's added to the room as a participant and
  that you @mentioned the exact display name.
- **Invalid API key:** check `agent_config.yaml` UUID/key pairs and the
  `GROQ_API_KEY` in `.env`.
- **SQL model not found:** set `SQL_ENGINEER_MODEL_LOCAL` to a tag you've pulled
  (`ollama list`), e.g. `qwen2.5-coder:7b`.
- **Want to see tool/handoff events in the room:** the adapter emits `error`
  events on failure; enable SDK debug logging with
  `logging.getLogger("thenvoi").setLevel(logging.DEBUG)`.
