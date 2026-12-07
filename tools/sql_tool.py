"""Safe, read-only SQL query tool over SQLite databases or in-memory DataFrames."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

FORBIDDEN_SQL_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX)\b",
    re.IGNORECASE,
)


def validate_readonly_sql(query: str) -> str:
    """Validate that a SQL query is a single read-only SELECT or WITH statement."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("SQL query cannot be empty.")

    # Disallow multiple statements via semicolon
    stripped_trailing = cleaned.rstrip(";").strip()
    if ";" in stripped_trailing:
        raise ValueError("Multiple SQL statements are not allowed.")

    if not re.match(r"^(SELECT|WITH)\b", stripped_trailing, re.IGNORECASE):
        raise ValueError("Only read-only SELECT or WITH queries are permitted.")

    match = FORBIDDEN_SQL_KEYWORDS.search(stripped_trailing)
    if match:
        raise ValueError(f"Forbidden SQL keyword detected: {match.group(1).upper()}")

    return stripped_trailing


def execute_readonly_sql(db_path: str | Path, query: str, params: tuple[Any, ...] = ()) -> pd.DataFrame:
    """Execute a validated read-only SQL query against a SQLite file."""
    safe_sql = validate_readonly_sql(query)
    resolved = Path(db_path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Database not found: {resolved}")

    uri = f"file:{resolved.as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        return pd.read_sql_query(safe_sql, conn, params=params)


def execute_sql_on_dataframes(
    tables: dict[str, pd.DataFrame],
    query: str,
    params: tuple[Any, ...] = (),
) -> pd.DataFrame:
    """Execute a validated read-only SQL query across uploaded/loaded DataFrames."""
    safe_sql = validate_readonly_sql(query)
    with sqlite3.connect(":memory:") as conn:
        for table_name, df in tables.items():
            safe_name = re.sub(r"[^a-zA-Z0-9_]", "_", table_name)
            df.to_sql(safe_name, conn, index=False, if_exists="replace")
        return pd.read_sql_query(safe_sql, conn, params=params)


def inspect_sqlite_schema(db_path: str | Path) -> dict[str, list[dict[str, str]]]:
    """Return table names and columns from a SQLite database (read-only)."""
    resolved = Path(db_path).resolve()
    uri = f"file:{resolved.as_posix()}?mode=ro"
    schema: dict[str, list[dict[str, str]]] = {}
    with sqlite3.connect(uri, uri=True) as conn:
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        for (tbl,) in tables:
            cols = conn.execute(f'PRAGMA table_info("{tbl}")').fetchall()
            schema[tbl] = [{"name": c[1], "type": c[2]} for c in cols]
    return schema

