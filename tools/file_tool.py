"""File ingestion utilities for CSV, Excel, JSON, Markdown, TXT, and PDF files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


SUPPORTED_TABULAR_EXTENSIONS = {".csv", ".xlsx", ".xls", ".json"}
SUPPORTED_DOC_EXTENSIONS = {".txt", ".md", ".pdf"}


def load_tabular_file(file_path: str | Path) -> pd.DataFrame:
    """Load a CSV, Excel, or JSON file into a Pandas DataFrame."""
    path = Path(file_path)
    ext = path.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(path)
    if ext in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if ext == ".json":
        return pd.read_json(path)
    raise ValueError(f"Unsupported tabular file extension: {ext}")


def load_tabular_bytes(filename: str, raw_bytes: bytes) -> pd.DataFrame:
    """Load uploaded file bytes (from Streamlit file_uploader) into a DataFrame."""
    import io

    ext = Path(filename).suffix.lower()
    buffer = io.BytesIO(raw_bytes)
    if ext == ".csv":
        return pd.read_csv(buffer)
    if ext in {".xlsx", ".xls"}:
        return pd.read_excel(buffer)
    if ext == ".json":
        return pd.read_json(buffer)
    raise ValueError(f"Unsupported tabular file extension: {ext}")


def read_document_text(file_path: str | Path) -> str:
    """Extract plain text from .txt, .md, or .pdf files."""
    path = Path(file_path)
    ext = path.suffix.lower()
    if ext in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="replace")
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages).strip()
    raise ValueError(f"Unsupported document extension: {ext}")


def read_document_bytes(filename: str, raw_bytes: bytes) -> str:
    """Extract plain text from uploaded .txt, .md, or .pdf bytes."""
    import io

    ext = Path(filename).suffix.lower()
    if ext in {".txt", ".md"}:
        return raw_bytes.decode("utf-8", errors="replace")
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages).strip()
    raise ValueError(f"Unsupported document extension: {ext}")


def discover_data_files(data_dir: str | Path) -> dict[str, Any]:
    """List tabular files and SQLite databases inside data_dir."""
    root = Path(data_dir)
    if not root.exists():
        return {"tabular": [], "databases": []}
    tabular = sorted(str(p) for p in root.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_TABULAR_EXTENSIONS)
    databases = sorted(str(p) for p in root.iterdir() if p.is_file() and p.suffix.lower() in {".db", ".sqlite", ".sqlite3"})
    return {"tabular": tabular, "databases": databases}

