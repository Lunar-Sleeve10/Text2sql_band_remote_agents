"""
core/validators.py — Deterministic validation utilities.

SQLValidator is moved unchanged from the monolith (forbidden-keyword safety
check). The deterministic chart pre-filter is defined here as a pure helper
that the Reporting Agent will call; it contains no LLM logic. Agent-specific
business logic (the Reviewer's checks, the Reporting narrative) lives in the
agent files, not here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from config import ChartType


class SQLValidator:
    FORBIDDEN = [
        "INSERT", "UPDATE", "DELETE", "DROP",
        "ALTER", "TRUNCATE", "ATTACH", "DETACH",
    ]

    @classmethod
    def validate(cls, sql: str) -> tuple[bool, str]:
        if not sql or not sql.strip():
            return False, "Empty query"

        sql_upper = sql.upper()
        sql_clean = re.sub(r"'[^']*'|\"[^\"]*\"", "", sql_upper)

        for keyword in cls.FORBIDDEN:
            if re.search(rf"\b{keyword}\b", sql_clean):
                return False, f"Forbidden: {keyword}"

        if not re.search(r"\bSELECT\b", sql_clean):
            return False, "Must contain SELECT"

        return True, ""


@dataclass(slots=True)
class ChartPreFilterResult:
    """Output of the deterministic chart pre-filter."""
    candidates: list[ChartType] = field(default_factory=list)
    confident: bool = False          # True => no LLM call needed
    chosen: ChartType | None = None  # set when confident
    reason: str = ""
