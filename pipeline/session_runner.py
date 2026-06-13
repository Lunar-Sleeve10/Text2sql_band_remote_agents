"""
band/session_runner.py — Session coordinator for the four-agent flow.

Sequences the agents using their typed Band message contracts and the shared
SessionContext:

    UserQuery
      -> Orchestrator        -> SchemaGroundedTask  (or ClarificationRequest)
      -> SQL Engineer        -> SQLResult
      -> Reviewer            -> RevisionRequest | ValidatedResult
         (RevisionRequest)   -> SQL Engineer (revision) -> SQLResult -> Reviewer
      -> Reporting Agent     -> FinalReport

This is the direct-invocation coordinator: it calls each agent's run()/arun()
method and passes Pydantic messages between them. The Band SDK transport plugs
in later behind this same sequencing (agents are unchanged; only the message
delivery mechanism differs). The runner owns the session lifecycle: it creates
the SessionContext with a live adapter, drives the flow, resolves the rendered
chart + result table for the caller, and tears the session down.

The single-revision cap is enforced by the Reviewer/SessionContext; the runner
additionally bounds the loop by BandConfig.MAX_REVISIONS as a safety guard.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import pandas as pd

from agents.base import TelemetrySink
from agents.orchestrator import ClarificationNeeded, QueryOrchestratorAgent
from agents.reporting import VisualizationReportingAgent
from agents.reviewer import InsightsComplianceReviewerAgent
from agents.sql_engineer import SQLEngineerAgent
from pipeline.models import (
    AgentEvent,
    ClarificationRequest,
    FinalReport,
    RevisionRequest,
    SchemaGroundedTask,
    SQLResult,
    UserQuery,
    ValidatedResult,
    make_envelope,
)
from pipeline.session_context import SessionContext, context_store
from config import BandConfig, DatabaseType, settings
from core.cache import SchemaCache
from core.database import make_adapter
from core.llm_router import LLMRouter
from models.state import DatabaseConfig

logger = logging.getLogger(__name__)

SessionStatus = Literal["completed", "clarification", "error"]


# ---------------------------------------------------------------------------
# Telemetry collection
# ---------------------------------------------------------------------------

class CollectingTelemetrySink(TelemetrySink):
    """Accumulates AgentEvents emitted during one session run."""

    def __init__(self) -> None:
        self.events: list[AgentEvent] = []

    def emit(self, event: AgentEvent) -> None:
        self.events.append(event)


# ---------------------------------------------------------------------------
# Result object returned to the caller (UI / API)
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class SessionResult:
    session_id: str
    status: SessionStatus
    final_report: Optional[FinalReport] = None
    clarification: Optional[ClarificationRequest] = None
    error: Optional[str] = None
    figure: Optional[Any] = None              # Plotly go.Figure or None
    dataframe: Optional[pd.DataFrame] = None  # full result table or None
    events: list[AgentEvent] = field(default_factory=list)
    llm_call_count: int = 0
    revision_occurred: bool = False


# ---------------------------------------------------------------------------
# Session runner
# ---------------------------------------------------------------------------

class SessionRunner:
    """
    Coordinates a single user query through the four agents.

    Agents are built once (using config defaults) unless injected. A fresh
    telemetry sink is bound to every agent on each run so events are isolated
    per session.
    """

    def __init__(
        self,
        *,
        router: Optional[LLMRouter] = None,
        orchestrator: Optional[QueryOrchestratorAgent] = None,
        sql_engineer: Optional[SQLEngineerAgent] = None,
        reviewer: Optional[InsightsComplianceReviewerAgent] = None,
        reporting: Optional[VisualizationReportingAgent] = None,
    ) -> None:
        self.orchestrator = orchestrator or QueryOrchestratorAgent(llm_router=router)
        self.sql_engineer = sql_engineer or SQLEngineerAgent(llm_router=router)
        self.reviewer = reviewer or InsightsComplianceReviewerAgent(llm_router=router)
        self.reporting = reporting or VisualizationReportingAgent(llm_router=router)

    # ------------------------------------------------------------------
    # Public entry points
    # ------------------------------------------------------------------

    def run(
        self,
        question: str,
        db_path: str,
        db_type: str = "sqlite",
        *,
        session_id: Optional[str] = None,
        clarification_count: int = 0,
        max_rows: Optional[int] = None,
        user_id: Optional[str] = None,
    ) -> SessionResult:
        session_id = session_id or self._new_session_id()
        sink = CollectingTelemetrySink()
        self._bind_telemetry(sink)

        try:
            ctx = self._setup_context(session_id, db_path, db_type, max_rows)
        except Exception as exc:
            logger.exception("Session setup failed")
            return SessionResult(session_id, "error", error=f"Database error: {exc}",
                                 events=sink.events)

        try:
            user_query = self._build_user_query(
                session_id, question, db_path, db_type, clarification_count, user_id
            )

            try:
                task: SchemaGroundedTask = self.orchestrator.run(user_query)
            except ClarificationNeeded as cn:
                return SessionResult(
                    session_id, "clarification",
                    clarification=cn.request,
                    events=sink.events,
                    llm_call_count=ctx.total_llm_calls(),
                )

            sql_result: SQLResult = self.sql_engineer.run(task)
            outcome = self.reviewer.run(sql_result)

            attempts = 0
            while isinstance(outcome, RevisionRequest) and attempts < BandConfig.MAX_REVISIONS:
                attempts += 1
                sql_result = self.sql_engineer.run_revision(outcome)
                outcome = self.reviewer.run(sql_result)

            if isinstance(outcome, RevisionRequest):
                return SessionResult(
                    session_id, "error",
                    error="Revision did not converge within the allowed limit.",
                    events=sink.events,
                    llm_call_count=ctx.total_llm_calls(),
                )

            validated: ValidatedResult = outcome
            report: FinalReport = self.reporting.run(validated)
            figure, dataframe = self._resolve_outputs(ctx, report)

            return SessionResult(
                session_id, "completed",
                final_report=report,
                figure=figure,
                dataframe=dataframe,
                events=sink.events,
                llm_call_count=report.llm_call_count,
                revision_occurred=report.revision_occurred,
            )
        except Exception as exc:
            logger.exception("Session run failed")
            return SessionResult(session_id, "error", error=str(exc),
                                 events=sink.events,
                                 llm_call_count=ctx.total_llm_calls())
        finally:
            self._cleanup(session_id)

    async def arun(
        self,
        question: str,
        db_path: str,
        db_type: str = "sqlite",
        *,
        session_id: Optional[str] = None,
        clarification_count: int = 0,
        max_rows: Optional[int] = None,
        user_id: Optional[str] = None,
    ) -> SessionResult:
        session_id = session_id or self._new_session_id()
        sink = CollectingTelemetrySink()
        self._bind_telemetry(sink)

        try:
            ctx = self._setup_context(session_id, db_path, db_type, max_rows)
        except Exception as exc:
            logger.exception("Session setup failed")
            return SessionResult(session_id, "error", error=f"Database error: {exc}",
                                 events=sink.events)

        try:
            user_query = self._build_user_query(
                session_id, question, db_path, db_type, clarification_count, user_id
            )

            try:
                task = await self.orchestrator.arun(user_query)
            except ClarificationNeeded as cn:
                return SessionResult(
                    session_id, "clarification",
                    clarification=cn.request,
                    events=sink.events,
                    llm_call_count=ctx.total_llm_calls(),
                )

            sql_result = await self.sql_engineer.arun(task)
            outcome = await self.reviewer.arun(sql_result)

            attempts = 0
            while isinstance(outcome, RevisionRequest) and attempts < BandConfig.MAX_REVISIONS:
                attempts += 1
                sql_result = await self.sql_engineer.arun_revision(outcome)
                outcome = await self.reviewer.arun(sql_result)

            if isinstance(outcome, RevisionRequest):
                return SessionResult(
                    session_id, "error",
                    error="Revision did not converge within the allowed limit.",
                    events=sink.events,
                    llm_call_count=ctx.total_llm_calls(),
                )

            validated = outcome
            report = await self.reporting.arun(validated)
            figure, dataframe = self._resolve_outputs(ctx, report)

            return SessionResult(
                session_id, "completed",
                final_report=report,
                figure=figure,
                dataframe=dataframe,
                events=sink.events,
                llm_call_count=report.llm_call_count,
                revision_occurred=report.revision_occurred,
            )
        except Exception as exc:
            logger.exception("Session run failed")
            return SessionResult(session_id, "error", error=str(exc),
                                 events=sink.events,
                                 llm_call_count=ctx.total_llm_calls())
        finally:
            self._cleanup(session_id)

    # ------------------------------------------------------------------
    # Setup / teardown
    # ------------------------------------------------------------------

    def _setup_context(
        self, session_id: str, db_path: str, db_type: str, max_rows: Optional[int]
    ) -> SessionContext:
        db_config = DatabaseConfig(
            db_type=self._coerce_db_type(db_type),
            connection_string=db_path,
            max_rows=max_rows or settings.db_max_rows,
            timeout=settings.db_timeout,
            read_only=settings.db_read_only,
        )
        adapter = make_adapter(db_config)
        # Warm the schema cache once for this database.
        SchemaCache.get_schema(db_path, adapter)

        if context_store.exists(session_id):
            context_store.remove(session_id)
        return context_store.create(session_id, adapter=adapter, db_config=db_config)

    def _cleanup(self, session_id: str) -> None:
        # Removing the context also closes the adapter. Outputs are resolved
        # before this runs, so the figure/dataframe in SessionResult are safe.
        if context_store.exists(session_id):
            context_store.remove(session_id)

    # ------------------------------------------------------------------
    # Message + output helpers
    # ------------------------------------------------------------------

    def _build_user_query(
        self,
        session_id: str,
        question: str,
        db_path: str,
        db_type: str,
        clarification_count: int,
        user_id: Optional[str],
    ) -> UserQuery:
        envelope = make_envelope(
            session_id=session_id,
            from_role="user",
            channel=BandConfig.CHANNEL_CONTROL,
            topic=BandConfig.TOPIC_CONTROL,
            to_role="orchestrator",
        )
        return UserQuery(
            envelope=envelope,
            question=question,
            db_path=db_path,
            db_type=db_type,
            clarification_count=clarification_count,
            user_id=user_id,
        )

    def _resolve_outputs(
        self, ctx: SessionContext, report: FinalReport
    ) -> tuple[Optional[Any], Optional[pd.DataFrame]]:
        figure: Optional[Any] = None
        if report.chart_spec_ref:
            artifact = ctx.get_artifact(report.chart_spec_ref)
            if isinstance(artifact, dict):
                figure = artifact.get("figure")

        dataframe: Optional[pd.DataFrame] = None
        if report.result_row_count > 0 and ctx.adapter is not None:
            max_rows = ctx.db_config.max_rows if ctx.db_config else settings.db_max_rows
            try:
                rows, columns = ctx.adapter.execute_query(report.sql_query, max_rows)
                dataframe = pd.DataFrame(rows, columns=columns)
            except Exception as exc:
                logger.warning("Could not materialize result table: %s", exc)
                dataframe = None
        return figure, dataframe

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------

    def _bind_telemetry(self, sink: TelemetrySink) -> None:
        self.orchestrator.telemetry = sink
        self.sql_engineer.telemetry = sink
        self.reviewer.telemetry = sink
        self.reporting.telemetry = sink

    @staticmethod
    def _coerce_db_type(db_type: str) -> DatabaseType:
        try:
            return DatabaseType(str(db_type).lower())
        except ValueError:
            logger.warning("Unknown db_type %r; defaulting to sqlite", db_type)
            return DatabaseType.SQLITE

    @staticmethod
    def _new_session_id() -> str:
        return f"sess-{uuid.uuid4().hex[:12]}"
