"""Lightweight local vector store using TF-IDF + cosine similarity.

Chosen intentionally over native C++ vector DB bindings so deployment works
reliably across Python 3.14, Windows, Linux, and Streamlit Community Cloud.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.documents import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class LocalVectorStore:
    """In-memory + JSON-serializable vector store for company documents."""

    def __init__(self, documents: list[Document] | None = None) -> None:
        self.documents: list[Document] = documents or []
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            lowercase=True,
        )
        self.matrix = None
        if self.documents:
            self._fit()

    def _fit(self) -> None:
        corpus = [doc.page_content for doc in self.documents]
        if corpus:
            self.matrix = self.vectorizer.fit_transform(corpus)
        else:
            self.matrix = None

    def add_documents(self, new_docs: list[Document]) -> None:
        """Append documents and rebuild the TF-IDF matrix."""
        if not new_docs:
            return
        self.documents.extend(new_docs)
        self._fit()

    def similarity_search_with_score(self, query: str, k: int = 4) -> list[tuple[Document, float]]:
        """Return top-k documents ranked by cosine similarity."""
        if not self.documents or self.matrix is None or not query.strip():
            return []
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).flatten()
        top_indices = np.argsort(scores)[::-1][:k]
        results: list[tuple[Document, float]] = []
        for idx in top_indices:
            score = float(scores[idx])
            if score > 0.01:
                results.append((self.documents[int(idx)], round(score, 4)))
        return results

    def save_metadata(self, index_dir: str | Path) -> Path:
        """Persist indexed chunks metadata as JSON for inspection."""
        out_dir = Path(index_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        payload: list[dict[str, Any]] = [
            {"content": d.page_content, "metadata": d.metadata} for d in self.documents
        ]
        out_file = out_dir / "chunks.json"
        out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_file

