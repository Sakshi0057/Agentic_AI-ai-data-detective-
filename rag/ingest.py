"""Document loading and semantic chunking for the RAG knowledge layer."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document

from tools.file_tool import SUPPORTED_DOC_EXTENSIONS, read_document_bytes, read_document_text


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[Document]:
    """Split text along markdown headings / paragraphs with character overlap."""
    cleaned = text.strip()
    if not cleaned:
        return []

    # Split first by double newline / markdown section boundaries
    raw_blocks = re.split(r"\n(?=#{1,3}\s)|\n{2,}", cleaned)
    chunks: list[Document] = []
    buffer = ""
    chunk_idx = 0

    for block in raw_blocks:
        block = block.strip()
        if not block:
            continue
        if len(buffer) + len(block) + 2 <= chunk_size:
            buffer = f"{buffer}\n\n{block}".strip() if buffer else block
        else:
            if buffer:
                chunks.append(
                    Document(
                        page_content=buffer,
                        metadata={"source": source, "chunk_id": chunk_idx},
                    )
                )
                chunk_idx += 1
                overlap_tail = buffer[-chunk_overlap:] if chunk_overlap > 0 else ""
                buffer = f"{overlap_tail}\n{block}".strip()
            else:
                # Single block exceeds chunk_size; slice with overlap
                start = 0
                step = max(chunk_size - chunk_overlap, 100)
                while start < len(block):
                    piece = block[start : start + chunk_size].strip()
                    if piece:
                        chunks.append(
                            Document(
                                page_content=piece,
                                metadata={"source": source, "chunk_id": chunk_idx},
                            )
                        )
                        chunk_idx += 1
                    start += step
                buffer = ""

    if buffer:
        chunks.append(
            Document(
                page_content=buffer,
                metadata={"source": source, "chunk_id": chunk_idx},
            )
        )
    return chunks


def ingest_directory(docs_dir: str | Path) -> list[Document]:
    """Load and chunk all supported documents inside a folder."""
    root = Path(docs_dir)
    if not root.exists():
        return []
    docs: list[Document] = []
    for path in sorted(root.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_DOC_EXTENSIONS:
            text = read_document_text(path)
            docs.extend(chunk_text(text, source=path.name))
    return docs


def ingest_uploaded_documents(uploaded_files: Iterable[tuple[str, bytes]]) -> list[Document]:
    """Load and chunk in-memory uploaded documents (filename, bytes)."""
    docs: list[Document] = []
    for filename, raw_bytes in uploaded_files:
        text = read_document_bytes(filename, raw_bytes)
        docs.extend(chunk_text(text, source=filename))
    return docs

