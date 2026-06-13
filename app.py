"""
app.py — Gradio application for the Band-based Text2SQL multi-agent system.

Thin presentation layer over the existing SessionRunner. Uploads a SQLite
database, accepts a natural-language question, runs the four-agent flow
(Orchestrator -> SQL Engineer -> Reviewer -> Reporting) and renders the agent
collaboration timeline, generated SQL, results, reviewer decisions, revision
activity, visualization, and final report.

All orchestration lives in SessionRunner; this module only builds messages'
inputs, dispatches on the returned SessionResult, and formats output panels.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import Optional

import gradio as gr
import pandas as pd
import plotly.graph_objects as go

from pipeline.models import AgentEvent
from pipeline.session_runner import SessionResult, SessionRunner
from config import LLMProvider, settings

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

ROLE_LABELS: dict[str, str] = {
    "orchestrator": "Orchestrator",
    "sql_engineer": "SQL Engineer",
    "reviewer": "Reviewer",
    "reporting_agent": "Reporting",
    "user": "User",
}

TIMELINE_HEADERS = ["Time", "Agent", "Event", "Detail"]
_EMPTY_DF = pd.DataFrame()


# ---------------------------------------------------------------------------
# Database inspection
# ---------------------------------------------------------------------------

def _table_info(db_path: str) -> tuple[str, int, Optional[str]]:
    """Return (name, table_count, error). error is None on success."""
    import os

    name = os.path.basename(db_path)
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10)
        try:
            cur = conn.cursor()
            cur.execute("SELECT count(*) FROM sqlite_master WHERE type='table';")
            count = int(cur.fetchone()[0])
        finally:
            conn.close()
        return name, count, None
    except Exception as exc:
        return name, 0, f"Not a readable SQLite database: {exc}"


def on_upload(file_path: Optional[str]) -> tuple[str, str, Optional[str], int]:
    """Handle a database upload. Returns (name_md, tables_md, db_path_state, clar_reset)."""
    if not file_path:
        return "No database loaded.", "", None, 0
    name, count, error = _table_info(file_path)
    if error:
        return f"**{name}**", f":warning: {error}", None, 0
    return (
        f"**{name}**",
        f"{count} table(s) detected.",
        file_path,
        0,
    )


# ---------------------------------------------------------------------------
# Telemetry / event formatting
# ---------------------------------------------------------------------------

def _format_ts(event: AgentEvent) -> str:
    ts = event.envelope.timestamp
    return ts.strftime("%H:%M:%S.%f")[:-3]


def _detail_text(event: AgentEvent) -> str:
    detail = event.detail or {}
    etype = event.event_type
    if etype == "task_started":
        return "started" + (" (revision)" if detail.get("revision") else "")
    if etype == "task_completed":
        latency = detail.get("latency_ms")
        suffix = f" ({latency} ms)" if latency is not None else ""
        return "completed" + (" (revision)" if detail.get("revision") else "") + suffix
    if etype == "llm_call":
        model = detail.get("model", "?")
        tin = detail.get("tokens_in", 0)
        tout = detail.get("tokens_out", 0)
        lat = detail.get("latency_ms", 0)
        return f"LLM call {model} ({tin}+{tout} tok, {lat} ms)"
    if etype == "tool_call":
        if detail.get("event"):
            extra = detail.get("chart_type") or detail.get("method") or ""
            return f"{detail['event']}" + (f": {extra}" if extra else "")
        if detail.get("decision"):
            issue = detail.get("issue") or detail.get("method") or ""
            return f"review {detail['decision']}" + (f" ({issue})" if issue else "")
        if detail.get("tool"):
            status = detail.get("status") or ("valid" if detail.get("valid") else "")
            return f"{detail['tool']}" + (f": {status}" if status else "")
        return "tool"
    if etype == "error":
        return f"error: {detail.get('error', 'unknown')}"
    return etype


def _build_timeline(events: list[AgentEvent]) -> pd.DataFrame:
    rows: list[list[str]] = []
    for event in events:
        rows.append(
            [
                _format_ts(event),
                ROLE_LABELS.get(event.role, event.role),
                event.event_type,
                _detail_text(event),
            ]
        )
    if not rows:
        return pd.DataFrame(columns=TIMELINE_HEADERS)
    return pd.DataFrame(rows, columns=TIMELINE_HEADERS)


def _review_method(events: list[AgentEvent]) -> str:
    for event in reversed(events):
        if (
            event.role == "reviewer"
            and event.event_type == "tool_call"
            and event.detail.get("decision") == "pass"
        ):
            return str(event.detail.get("method", "deterministic"))
    return "deterministic"


def _revision_issue(events: list[AgentEvent]) -> Optional[str]:
    for event in events:
        if (
            event.role == "reviewer"
            and event.event_type == "tool_call"
            and event.detail.get("decision") == "revise"
        ):
            return str(event.detail.get("issue", "unknown"))
    return None


def _chart_rule(events: list[AgentEvent]) -> Optional[str]:
    for event in events:
        if event.detail.get("event") == "chart_selected":
            return str(event.detail.get("rule") or event.detail.get("chart_type") or "")
    return None


# ---------------------------------------------------------------------------
# Panel rendering
# ---------------------------------------------------------------------------

def _cleared_panels(
    status_md: str,
) -> tuple[str, pd.DataFrame, str, str, pd.DataFrame, Optional[go.Figure], str]:
    return status_md, _EMPTY_DF, "", "", _EMPTY_DF, None, ""


def _render_completed(
    res: SessionResult,
) -> tuple[str, pd.DataFrame, str, str, pd.DataFrame, Optional[go.Figure], str]:
    report = res.final_report
    assert report is not None

    timeline = _build_timeline(res.events)

    sql_code = report.sql_query or "-- no SQL generated"

    issue = _revision_issue(res.events)
    if res.revision_occurred:
        revision_md = (
            "**A revision cycle occurred.** "
            + (f"Reviewer flagged: `{issue}`. " if issue else "")
            + "The SQL shown above is the revised, final query."
        )
    else:
        revision_md = "No revision was needed."

    if res.dataframe is not None and not res.dataframe.empty:
        results_df = res.dataframe
    else:
        results_df = _EMPTY_DF

    figure = res.figure

    method = _review_method(res.events)
    rule = _chart_rule(res.events)
    chart_label = report.chart_type.value if report.chart_type else "table"

    quality_bits = [f"{report.result_row_count} row(s) returned"]
    if res.revision_occurred:
        quality_bits.append("result produced after one revision")
    if issue:
        quality_bits.append(f"reviewer issue: {issue}")
    quality_summary = "; ".join(quality_bits) + "."

    if report.result_row_count == 0:
        status_md = "### Completed — but the query returned no rows."
    else:
        status_md = "### Completed"

    report_md = (
        f"### Executive Summary\n\n{report.narrative_summary}\n\n"
        f"---\n\n"
        f"- **Question:** {report.normalized_question}\n"
        f"- **Visualization:** {chart_label}"
        + (f" (rule: {rule})" if rule else "")
        + "\n"
        f"- **Review method:** {method}\n"
        f"- **Revision applied:** {'yes' if res.revision_occurred else 'no'}\n"
        f"- **Data quality:** {quality_summary}\n"
        f"- **Total latency:** {report.total_latency_seconds:.2f}s\n"
        f"- **LLM calls:** {report.llm_call_count}\n"
    )

    return status_md, timeline, sql_code, revision_md, results_df, figure, report_md


def _render_clarification(
    res: SessionResult,
) -> tuple[str, pd.DataFrame, str, str, pd.DataFrame, Optional[go.Figure], str]:
    timeline = _build_timeline(res.events)
    msg = res.clarification.clarification_message if res.clarification else (
        "The question needs clarification."
    )
    count = res.clarification.clarification_count if res.clarification else 0
    status_md = (
        f"### Clarification needed (attempt {count})\n\n{msg}\n\n"
        "Refine your question above and submit again."
    )
    status, _, sql, rev, results, fig, report = _cleared_panels(status_md)
    return status, timeline, sql, rev, results, fig, report


def _render_error(
    res: SessionResult,
) -> tuple[str, pd.DataFrame, str, str, pd.DataFrame, Optional[go.Figure], str]:
    timeline = _build_timeline(res.events)
    status_md = f"### Error\n\n{res.error or 'Unknown error.'}"
    status, _, sql, rev, results, fig, report = _cleared_panels(status_md)
    return status, timeline, sql, rev, results, fig, report


# ---------------------------------------------------------------------------
# Submit handler
# ---------------------------------------------------------------------------

def _apply_runtime_settings(groq_api_key: str, sql_local: bool) -> None:
    if groq_api_key and groq_api_key.strip():
        settings.groq_api_key = groq_api_key.strip()
    settings.sql_engineer_provider = (
        LLMProvider.OLLAMA if sql_local else LLMProvider.GROQ
    )


def on_submit(
    question: str,
    db_path: Optional[str],
    clarification_count: int,
    groq_api_key: str,
    sql_local: bool,
) -> tuple[str, pd.DataFrame, str, str, pd.DataFrame, Optional[go.Figure], str, int]:
    if not db_path:
        s, t, sql, rev, r, fig, rep = _cleared_panels(
            "### Please upload a SQLite database first."
        )
        return s, t, sql, rev, r, fig, rep, 0
    if not question or not question.strip():
        s, t, sql, rev, r, fig, rep = _cleared_panels(
            "### Please enter a question."
        )
        return s, t, sql, rev, r, fig, rep, clarification_count

    _apply_runtime_settings(groq_api_key, sql_local)

    try:
        runner = SessionRunner()
        res = runner.run(
            question.strip(),
            db_path,
            clarification_count=clarification_count,
        )
    except Exception as exc:  # defensive: SessionRunner already catches internally
        logger.exception("Unexpected runner failure")
        s, t, sql, rev, r, fig, rep = _cleared_panels(f"### Error\n\n{exc}")
        return s, t, sql, rev, r, fig, rep, 0

    if res.status == "clarification":
        out = _render_clarification(res)
        next_count = res.clarification.clarification_count if res.clarification else 0
        return (*out, next_count)

    if res.status == "error":
        return (*_render_error(res), 0)

    return (*_render_completed(res), 0)


# ---------------------------------------------------------------------------
# UI construction
# ---------------------------------------------------------------------------

def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Band Text2SQL — Multi-Agent Analytics") as demo:
        gr.Markdown(
            "# Band Text2SQL — Multi-Agent Analytics\n"
            "Upload a SQLite database, ask a question, and watch four agents "
            "collaborate through Band: Orchestrator, SQL Engineer, Reviewer, "
            "and Reporting."
        )

        db_path_state = gr.State(value=None)
        clar_state = gr.State(value=0)

        with gr.Row():
            with gr.Column(scale=2):
                # --- Database Panel ---
                with gr.Group():
                    gr.Markdown("### Database")
                    db_file = gr.File(
                        label="Upload SQLite database",
                        file_types=[".db", ".sqlite", ".sqlite3"],
                        type="filepath",
                    )
                    db_name = gr.Markdown("No database loaded.")
                    db_tables = gr.Markdown("")

                # --- Query Panel ---
                with gr.Group():
                    gr.Markdown("### Question")
                    question = gr.Textbox(
                        label="Ask in natural language",
                        placeholder="e.g. Top 10 customers by total revenue",
                        lines=3,
                    )
                    submit_btn = gr.Button("Run", variant="primary")

                # --- Settings ---
                with gr.Accordion("Model settings", open=False):
                    groq_key = gr.Textbox(
                        label="Groq API key (optional; overrides env)",
                        type="password",
                    )
                    sql_local = gr.Checkbox(
                        label="Run SQL model locally via Ollama",
                        value=settings.sql_engineer_provider == LLMProvider.OLLAMA,
                    )

            with gr.Column(scale=3):
                status_box = gr.Markdown("")

                with gr.Tabs():
                    with gr.Tab("Report"):
                        report_box = gr.Markdown("")
                    with gr.Tab("Visualization"):
                        chart_plot = gr.Plot(label="Chart")
                    with gr.Tab("Results"):
                        results_df = gr.Dataframe(
                            label="Query results", interactive=False, wrap=True
                        )
                    with gr.Tab("SQL"):
                        sql_code = gr.Code(label="Generated SQL", language="sql")
                        revision_box = gr.Markdown("")
                    with gr.Tab("Agent Activity"):
                        timeline_df = gr.Dataframe(
                            headers=TIMELINE_HEADERS,
                            label="Collaboration timeline",
                            interactive=False,
                            wrap=True,
                        )

        # --- Wiring ---
        db_file.change(
            fn=on_upload,
            inputs=[db_file],
            outputs=[db_name, db_tables, db_path_state, clar_state],
        )

        submit_outputs = [
            status_box,
            timeline_df,
            sql_code,
            revision_box,
            results_df,
            chart_plot,
            report_box,
            clar_state,
        ]
        submit_btn.click(
            fn=on_submit,
            inputs=[question, db_path_state, clar_state, groq_key, sql_local],
            outputs=submit_outputs,
        )
        question.submit(
            fn=on_submit,
            inputs=[question, db_path_state, clar_state, groq_key, sql_local],
            outputs=submit_outputs,
        )

    return demo


def main() -> None:
    demo = build_ui()
    demo.launch(server_port=settings.gradio_port, share=settings.gradio_share,
                show_error=True)


if __name__ == "__main__":
    main()
