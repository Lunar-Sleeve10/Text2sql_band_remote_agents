"""
config.py — Central configuration for the Text2SQL Band multi-agent system.

All environment variables, model names, provider routing, and Band room
constants live here. Switching between local/Groq/cloud is a one-field change.
"""

from __future__ import annotations

import os
from enum import Enum
from typing import Optional

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class LLMProvider(str, Enum):
    OLLAMA = "ollama"
    GROQ = "groq"
    AIML = "aiml"         # AI/ML API credits from hackathon
    FEATHERLESS = "featherless"
    OPENAI = "openai"     # Generic fallback


class DatabaseType(str, Enum):
    SQLITE = "sqlite"
    POSTGRES = "postgres"
    MYSQL = "mysql"
    BIGQUERY = "bigquery"


class ExecutionMode(str, Enum):
    DIRECT_SQL = "direct_sql"
    LIGHT_PLAN = "light_plan"
    FULL_PLAN = "full_plan"


class ReviewMethod(str, Enum):
    DETERMINISTIC = "deterministic"
    LLM_ASSISTED = "llm_assisted"


class IssueType(str, Enum):
    EMPTY_RESULT = "empty_result"
    WRONG_AGGREGATION = "wrong_aggregation"
    MISSING_LIMIT = "missing_limit"
    MISSING_ORDER = "missing_order"
    NULL_HEAVY = "null_heavy"
    OTHER = "other"


class ChartType(str, Enum):
    PIE = "pie"
    BAR = "bar"
    HORIZONTAL_BAR = "horizontal_bar"
    LINE = "line"
    SCATTER = "scatter"
    STACKED_BAR = "stacked_bar"
    GROUPED_BAR = "grouped_bar"
    NONE = "none"


# ---------------------------------------------------------------------------
# Model name constants — change here to switch models everywhere
# ---------------------------------------------------------------------------

class ModelNames:
    # Orchestrator: fast classification, cheap, Groq free tier
    ORCHESTRATOR = "groq/llama-3.1-8b-instant"

    # SQL Engineer: code-specialized, runs locally on RTX 4060 8GB
    SQL_ENGINEER_LOCAL = "qwen2.5-coder:7b-q5_K_M"   # Ollama model tag
    SQL_ENGINEER_CLOUD = "groq/llama-3.1-70b-versatile"  # Groq fallback

    # Reviewer: fast, cheap — mostly deterministic so LLM path is rare
    REVIEWER = "groq/llama-3.1-8b-instant"

    # Reporting / narrative summary: fast, cheap
    REPORTING = "groq/llama-3.1-8b-instant"


# ---------------------------------------------------------------------------
# Band room / channel constants
# ---------------------------------------------------------------------------

class BandConfig:
    # Room name prefix — full room = f"{ROOM_PREFIX}{session_id}"
    ROOM_PREFIX = "session:"

    # System room for agent presence/discovery
    REGISTRY_ROOM = "system:registry"

    # Channels within a session room
    CHANNEL_TASKS = "tasks"
    CHANNEL_CONTROL = "control"
    CHANNEL_TELEMETRY = "telemetry"

    # Topic values for task channel messages
    TOPIC_HANDOFF = "handoff"
    TOPIC_REVIEW = "review"
    TOPIC_REVISION = "revision"
    TOPIC_COMPLETION = "completion"
    TOPIC_CONTROL = "control"

    # Hard caps
    MAX_REVISIONS = 1          # Reviewer can request at most one revision
    MAX_CLARIFICATIONS = 3     # Orchestrator will give up after this many

    # Result sample size sent in Band messages (keeps payloads small)
    RESULT_SAMPLE_ROWS = 5


# ---------------------------------------------------------------------------
# Main settings object — reads from environment / .env file
# ---------------------------------------------------------------------------

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Database ---
    db_path: str = Field(default="chinook.db", alias="DB_PATH")
    db_type: DatabaseType = Field(default=DatabaseType.SQLITE, alias="DB_TYPE")
    db_max_rows: int = Field(default=1000, alias="DB_MAX_ROWS")
    db_timeout: int = Field(default=30, alias="DB_TIMEOUT")
    db_read_only: bool = Field(default=True, alias="DB_READ_ONLY")

    # --- Provider selection ---
    # Change this one field to switch the whole system between local and cloud.
    orchestrator_provider: LLMProvider = Field(
        default=LLMProvider.GROQ, alias="ORCHESTRATOR_PROVIDER"
    )
    sql_engineer_provider: LLMProvider = Field(
        default=LLMProvider.OLLAMA, alias="SQL_ENGINEER_PROVIDER"
    )
    reviewer_provider: LLMProvider = Field(
        default=LLMProvider.GROQ, alias="REVIEWER_PROVIDER"
    )
    reporting_provider: LLMProvider = Field(
        default=LLMProvider.GROQ, alias="REPORTING_PROVIDER"
    )

    # --- Model names (override defaults if needed) ---
    orchestrator_model: str = Field(
        default=ModelNames.ORCHESTRATOR, alias="ORCHESTRATOR_MODEL"
    )
    sql_engineer_model_local: str = Field(
        default=ModelNames.SQL_ENGINEER_LOCAL, alias="SQL_ENGINEER_MODEL_LOCAL"
    )
    sql_engineer_model_cloud: str = Field(
        default=ModelNames.SQL_ENGINEER_CLOUD, alias="SQL_ENGINEER_MODEL_CLOUD"
    )
    reviewer_model: str = Field(
        default=ModelNames.REVIEWER, alias="REVIEWER_MODEL"
    )
    reporting_model: str = Field(
        default=ModelNames.REPORTING, alias="REPORTING_MODEL"
    )

    # --- API keys ---
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    aiml_api_key: str = Field(default="", alias="AIML_API_KEY")
    featherless_api_key: str = Field(default="", alias="FEATHERLESS_API_KEY")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")

    # --- Ollama ---
    ollama_base_url: str = Field(
        default="http://localhost:11434", alias="OLLAMA_BASE_URL"
    )

    # --- Band ---
    band_api_url: str = Field(default="", alias="BAND_API_URL")
    band_api_key: str = Field(default="", alias="BAND_API_KEY")
    # When False, session_runner uses direct Python calls (no Band SDK).
    # Set to True only after Band SDK integration is verified.
    use_band: bool = Field(default=False, alias="USE_BAND")

    # --- LLM behaviour ---
    llm_temperature: float = Field(default=0.1, alias="LLM_TEMPERATURE")
    llm_max_tokens: int = Field(default=2048, alias="LLM_MAX_TOKENS")

    # --- Application ---
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    gradio_share: bool = Field(default=False, alias="GRADIO_SHARE")
    gradio_port: int = Field(default=7860, alias="GRADIO_PORT")

    # --- Orchestrator merged-call mode ---
    # "merged" = single combined LLM call (production)
    # "legacy" = three separate calls (A/B testing fallback)
    orchestrator_mode: str = Field(default="merged", alias="ORCHESTRATOR_MODE")

    # --- Optional query pattern cache (demo reliability optimization) ---
    enable_query_cache: bool = Field(default=False, alias="ENABLE_QUERY_CACHE")

    @field_validator("llm_temperature")
    @classmethod
    def clamp_temperature(cls, v: float) -> float:
        return max(0.0, min(1.0, v))

    @field_validator("orchestrator_mode")
    @classmethod
    def validate_orchestrator_mode(cls, v: str) -> str:
        if v not in {"merged", "legacy"}:
            raise ValueError("orchestrator_mode must be 'merged' or 'legacy'")
        return v

    @model_validator(mode="after")
    def warn_missing_keys(self) -> "Settings":
        """Log warnings for missing API keys based on configured providers."""
        providers_needing_groq = {
            self.orchestrator_provider,
            self.reviewer_provider,
            self.reporting_provider,
        }
        if self.sql_engineer_provider != LLMProvider.OLLAMA:
            providers_needing_groq.add(self.sql_engineer_provider)

        if LLMProvider.GROQ in providers_needing_groq and not self.groq_api_key:
            import warnings
            warnings.warn(
                "GROQ_API_KEY is not set but GROQ provider is configured.",
                stacklevel=2,
            )
        if LLMProvider.AIML in providers_needing_groq and not self.aiml_api_key:
            import warnings
            warnings.warn(
                "AIML_API_KEY is not set but AIML provider is configured.",
                stacklevel=2,
            )
        return self

    def sql_engineer_model(self) -> str:
        """Return the correct model name based on active provider."""
        if self.sql_engineer_provider == LLMProvider.OLLAMA:
            return self.sql_engineer_model_local
        return self.sql_engineer_model_cloud

    def api_key_for(self, provider: LLMProvider) -> str:
        """Return the API key for a given provider."""
        mapping = {
            LLMProvider.GROQ: self.groq_api_key,
            LLMProvider.AIML: self.aiml_api_key,
            LLMProvider.FEATHERLESS: self.featherless_api_key,
            LLMProvider.OPENAI: self.openai_api_key,
            LLMProvider.OLLAMA: "",   # No API key needed
        }
        return mapping.get(provider, "")


# ---------------------------------------------------------------------------
# Module-level singleton — import this everywhere
# ---------------------------------------------------------------------------

settings = Settings()
