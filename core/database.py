"""
core/database.py — Database adapters.

Moved verbatim (logic-preserving) from the monolith. These are deterministic,
thread-safe, and have no LLM or Band knowledge. SQLiteAdapter is the primary
target; GenericDatabaseAdapter is a fallback shim.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from abc import ABC, abstractmethod
from threading import Lock
from typing import Any

from models.state import DatabaseConfig

logger = logging.getLogger(__name__)


class DatabaseAdapter(ABC):
    @abstractmethod
    def get_tables(self) -> list[str]: ...

    @abstractmethod
    def get_columns(self, table_name: str) -> list[str]: ...

    @abstractmethod
    def execute_query(
        self, query: str, limit: int
    ) -> tuple[list[Any], list[str]]: ...

    @abstractmethod
    def get_schema_info(self, tables: list[str]) -> str: ...

    @abstractmethod
    def get_full_schema(self) -> str: ...

    @abstractmethod
    def close(self) -> None: ...


class SQLiteAdapter(DatabaseAdapter):
    def __init__(self, config: DatabaseConfig) -> None:
        self.config = config
        self.conn: sqlite3.Connection | None = None
        self._lock = Lock()
        self._connect()

    def _connect(self) -> None:
        try:
            mode = "ro" if self.config.read_only else "rwc"
            self.conn = sqlite3.connect(
                f"file:{self.config.connection_string}?mode={mode}",
                uri=True,
                timeout=self.config.timeout,
                check_same_thread=False,
            )
            logger.info("Connected to SQLite: %s", self.config.connection_string)
        except Exception as exc:
            logger.error("SQLite connection failed: %s", exc)
            raise

    def get_tables(self) -> list[str]:
        with self._lock:
            assert self.conn is not None
            cursor = self.conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            return [row[0] for row in cursor.fetchall()]

    def get_columns(self, table_name: str) -> list[str]:
        with self._lock:
            assert self.conn is not None
            cursor = self.conn.cursor()
            cursor.execute(f"PRAGMA table_info({self._sanitize(table_name)});")
            return [row[1] for row in cursor.fetchall()]

    def execute_query(
        self, query: str, limit: int
    ) -> tuple[list[Any], list[str]]:
        with self._lock:
            assert self.conn is not None
            cursor = self.conn.cursor()
            cursor.execute(query)
            results = cursor.fetchmany(limit)
            columns = (
                [desc[0] for desc in cursor.description]
                if cursor.description
                else []
            )
            return results, columns

    def get_schema_info(self, tables: list[str]) -> str:
        schema_parts: list[str] = []
        with self._lock:
            assert self.conn is not None
            cursor = self.conn.cursor()
            for table in tables:
                safe_table = self._sanitize(table)
                cursor.execute(f"PRAGMA table_info({safe_table});")
                columns = cursor.fetchall()
                col_info = [f"{col[1]} {col[2]}" for col in columns]
                schema_parts.append(f"{table}({', '.join(col_info)})")
        return "\n".join(schema_parts)

    def get_full_schema(self) -> str:
        return self.get_schema_info(self.get_tables())

    @staticmethod
    def _sanitize(name: str) -> str:
        if not re.match(r"^[a-zA-Z0-9_]+$", name):
            raise ValueError(f"Invalid identifier: {name}")
        return name

    def close(self) -> None:
        if self.conn:
            self.conn.close()
            self.conn = None


class GenericDatabaseAdapter(DatabaseAdapter):
    """Fallback adapter — currently shims onto SQLite for non-sqlite db_type."""

    def __init__(self, config: DatabaseConfig) -> None:
        self.config = config
        self.conn: sqlite3.Connection | None = None
        self._lock = Lock()
        self._connect()

    def _connect(self) -> None:
        logger.warning("Using SQLite fallback for db_type: %s", self.config.db_type)
        mode = "ro" if self.config.read_only else "rwc"
        self.conn = sqlite3.connect(
            f"file:{self.config.connection_string}?mode={mode}",
            uri=True,
            timeout=self.config.timeout,
            check_same_thread=False,
        )

    def get_tables(self) -> list[str]:
        with self._lock:
            assert self.conn is not None
            cursor = self.conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            return [row[0] for row in cursor.fetchall()]

    def get_columns(self, table_name: str) -> list[str]:
        with self._lock:
            assert self.conn is not None
            cursor = self.conn.cursor()
            cursor.execute(f"PRAGMA table_info({table_name});")
            return [row[1] for row in cursor.fetchall()]

    def execute_query(
        self, query: str, limit: int
    ) -> tuple[list[Any], list[str]]:
        with self._lock:
            assert self.conn is not None
            cursor = self.conn.cursor()
            cursor.execute(query)
            results = cursor.fetchmany(limit)
            columns = (
                [desc[0] for desc in cursor.description]
                if cursor.description
                else []
            )
            return results, columns

    def get_schema_info(self, tables: list[str]) -> str:
        schema_parts: list[str] = []
        with self._lock:
            assert self.conn is not None
            cursor = self.conn.cursor()
            for table in tables:
                cursor.execute(f"PRAGMA table_info({table});")
                columns = cursor.fetchall()
                col_info = [f"{col[1]} {col[2]}" for col in columns]
                schema_parts.append(f"{table}({', '.join(col_info)})")
        return "\n".join(schema_parts)

    def get_full_schema(self) -> str:
        return self.get_schema_info(self.get_tables())

    def close(self) -> None:
        if self.conn:
            self.conn.close()
            self.conn = None


def make_adapter(config: DatabaseConfig) -> DatabaseAdapter:
    """Factory: choose adapter based on db_type."""
    from config import DatabaseType

    if config.db_type == DatabaseType.SQLITE:
        return SQLiteAdapter(config)
    return GenericDatabaseAdapter(config)
