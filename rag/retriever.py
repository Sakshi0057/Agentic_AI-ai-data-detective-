"""RAG retriever wrapper returning grounded business context with citations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from langchain_core.documents import Document

from rag.ingest import ingest_directory, ingest_uploaded_documents
from rag.vector_store import LocalVectorStore


def build_knowledge_base(
    docs_dir: str | Path | None = None,
    uploaded_docs: Iterable[tuple[str, bytes]] = (),
) -> LocalVectorStore:
    """Build a LocalVectorStore from workspace docs and optional user uploads."""
    all_docs: list[Document] = []
    if docs_dir is not None:
        all_docs.extend(ingest_directory(docs_dir))
    uploaded_list = list(uploaded_docs)
    if uploaded_list:
        all_docs.extend(ingest_uploaded_documents(uploaded_list))
    return LocalVectorStore(all_docs)


def retrieve_business_context(
    store: LocalVectorStore | None,
    queries: list[str],
    k_per_query: int = 3,
) -> list[dict[str, Any]]:
    """Retrieve unique relevant chunks across one or more investigation queries."""
    if store is None or not store.documents:
        return []

    seen_keys: set[tuple[str, int]] = set()
    hits: list[dict[str, Any]] = []

    for q in queries:
        for doc, score in store.similarity_search_with_score(q, k=k_per_query):
            src = str(doc.metadata.get("source", "unknown"))
            cid = int(doc.metadata.get("chunk_id", 0))
            key = (src, cid)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            hits.append(
                {
                    "source": src,
                    "chunk_id": cid,
                    "score": score,
                    "content": doc.page_content,
                    "matched_query": q,
                }
            )

    hits.sort(key=lambda item: item["score"], reverse=True)
    return hits[:6]

