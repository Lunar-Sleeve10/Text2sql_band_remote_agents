"""
band/models.py — Pydantic v2 message contracts for inter-agent Band messages.

These are the FROZEN message schemas from the approved Band Collaboration
Design. Every inter-agent message carries a MessageEnvelope plus a payload.
Schema text never travels in these messages — only context_ref (the session
id) which agents use to look up SessionContext locally.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from config import ChartType, IssueType, ReviewMethod

# Role identifiers used across the system
Role = Literal[
    "user",
    "orchestrator",
    "sql_engineer",
    "reviewer",
    "reporting_agent",
]

Channel = Literal["tasks", "control", "telemetry"]
Topic = Literal["handoff", "review", "revision", "completion", "control"]
Complexity = Literal["simple", "medium", "complex"]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _new_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Common envelope — embedded in every message
# ---------------------------------------------------------------------------

class MessageEnvelope(BaseModel):
    model_config = ConfigDict(frozen=False, extra="forbid")

    message_id: str = Field(default_factory=_new_id)
    trace_id: str                       # == session_id, constant across flow
    audit_id: str = Field(default_factory=_new_id)
    session_id: str                     # room identifier
    timestamp: datetime = Field(default_factory=_utcnow)
    from_role: Role
    to_role: Optional[Role] = None      # None == broadcast
    channel: Channel
    topic: Topic
    context_ref: str                    # == session_id, key into SessionContext
    revision_count: int = 0             # 0 = first pass, 1 = after one revision


class BandMessage(BaseModel):
    """Base for all message payloads. Carries the envelope."""
    model_config = ConfigDict(extra="forbid")

    envelope: MessageEnvelope


# ---------------------------------------------------------------------------
# Control channel: entry + human-in-the-loop
# ---------------------------------------------------------------------------

class UserQuery(BandMessage):
    question: str
    db_path: str
    db_type: str = "sqlite"
    clarification_count: int = 0
    user_id: Optional[str] = None
    session_started_at: datetime = Field(default_factory=_utcnow)


class ClarificationRequest(BandMessage):
    clarification_message: str
    clarification_count: int


class ClarificationResponse(BandMessage):
    clarified_question: str


# ---------------------------------------------------------------------------
# Tasks channel: the actual agent collaboration
# ---------------------------------------------------------------------------

class TableColumnSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    table: str
    columns: list[str] = Field(default_factory=list)


class Grounding(BaseModel):
    """
    Orchestrator-derived state that downstream agents need but would otherwise
    live only in the orchestrator's process. Carried inside messages so each
    Band agent (separate process) can hydrate its own SessionContext.
    """
    model_config = ConfigDict(extra="forbid")

    normalized_question: str = ""
    query_pattern: str = ""
    complexity: str = ""
    revision_count: int = 0


class SchemaGroundedTask(BandMessage):
    normalized_question: str
    complexity: Complexity
    query_pattern: str                  # "ranking" | "share" | "comparison" | ...
    selections: list[TableColumnSelection]
    subtasks: list[str] = Field(default_factory=list)
    schema_digest_ref: str              # key into shared schema cache, not schema


class SQLResult(BandMessage):
    sql_query: str
    execution_status: Literal["success", "error"]
    error_message: Optional[str] = None
    result_columns: list[str] = Field(default_factory=list)
    result_row_count: int = 0
    result_sample: list[dict[str, Any]] = Field(default_factory=list)  # capped
    model_used: str
    generation_attempt: int = 1
    grounding: Optional[Grounding] = None   # carried for cross-process hydration


class ReviewRequest(BandMessage):
    """Thin semantic wrapper. SQLResult IS the review request in practice."""
    sql_result: SQLResult
    original_question: str
    query_pattern: str
    review_focus: list[str] = Field(
        default_factory=lambda: ["row_count", "null_ratio", "pattern_match"]
    )


class RevisionRequest(BandMessage):
    issue_type: IssueType
    revision_hint: str                  # actionable, specific instruction
    previous_sql: str
    must_succeed: bool = True           # true when revision_count will become 1


class ValidatedResult(BandMessage):
    sql_result: SQLResult
    verdict: Literal["pass"]            # only emitted on pass
    data_quality_notes: list[str] = Field(default_factory=list)
    review_method: ReviewMethod
    revision_applied: bool = False
    grounding: Optional[Grounding] = None   # carried for cross-process hydration


class FinalReport(BandMessage):
    normalized_question: str
    sql_query: str
    result_columns: list[str]
    result_row_count: int
    chart_type: Optional[ChartType] = None
    chart_spec_ref: Optional[str] = None   # reference, not inlined figure JSON
    narrative_summary: str
    total_latency_seconds: float
    llm_call_count: int
    revision_occurred: bool = False


# ---------------------------------------------------------------------------
# Telemetry channel
# ---------------------------------------------------------------------------

class AgentEvent(BandMessage):
    event_type: Literal[
        "task_started", "task_completed", "llm_call", "tool_call", "error"
    ]
    role: Role
    detail: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Presence / discovery (system:registry room)
# ---------------------------------------------------------------------------

class Presence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Role
    agent_id: str
    status: Literal["online", "offline", "busy"] = "online"
    model_backend: str
    announced_at: datetime = Field(default_factory=_utcnow)


# ---------------------------------------------------------------------------
# Control-flow terminal signals
# ---------------------------------------------------------------------------

class FlowComplete(BandMessage):
    final_report_ref: str


class FlowError(BandMessage):
    error_message: str
    failed_role: Role
    recoverable: bool = False


# ---------------------------------------------------------------------------
# Envelope factory — reduces boilerplate when agents construct messages
# ---------------------------------------------------------------------------

def make_envelope(
    *,
    session_id: str,
    from_role: Role,
    channel: Channel,
    topic: Topic,
    to_role: Optional[Role] = None,
    revision_count: int = 0,
) -> MessageEnvelope:
    """Construct an envelope with trace_id and context_ref bound to session_id."""
    return MessageEnvelope(
        trace_id=session_id,
        session_id=session_id,
        context_ref=session_id,
        from_role=from_role,
        to_role=to_role,
        channel=channel,
        topic=topic,
        revision_count=revision_count,
    )
