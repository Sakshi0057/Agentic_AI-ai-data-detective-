"""Shared LangGraph state schema and runtime context registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, TypedDict

import pandas as pd

from config.llm import LLMConfig
from rag.vector_store import LocalVectorStore


@dataclass
class InvestigationRuntime:
    """Non-serializable runtime objects accessed by agents via run_id."""

    datasets: dict[str, pd.DataFrame] = field(default_factory=dict)
    primary_table: str = "sales"
    vector_store: Optional[LocalVectorStore] = None
    llm: Optional[Any] = None
    llm_config: Optional[LLMConfig] = None


# In-process registry keyed by run_id so LangGraph state stays JSON-serializable.
RUNTIME_REGISTRY: dict[str, InvestigationRuntime] = {}


class HypothesisItem(TypedDict, total=False):
    id: str
    title: str
    target_agent: str
    dimension_hint: str
    rationale: str
    status: str  # pending | supported | weak | rejected | insufficient
    confidence: float


class EvidenceItem(TypedDict, total=False):
    hypothesis_id: str
    agent: str
    tool: str
    finding: str
    metric_name: str
    baseline_value: float
    target_value: float
    pct_change: float
    contribution_to_delta_pct: float
    supports_root_cause: bool
    citation: str


class InvestigationState(TypedDict, total=False):
    """Typed shared state passed between all LangGraph nodes."""

    run_id: str
    user_question: str
    followup_context: str
    kpi_name: str
    time_col: str
    target_period: str
    baseline_period: str
    available_data_sources: list[str]
    data_profile: dict[str, Any]
    kpi_summary: dict[str, Any]

    hypotheses: list[HypothesisItem]
    investigation_plan: list[str]
    investigation_tasks: list[str]
    completed_agents: list[str]
    next_agent: str
    iteration_count: int
    max_iterations: int

    evidence: list[EvidenceItem]
    contradicting_evidence: list[EvidenceItem]
    rag_context: list[dict[str, Any]]
    sql_queries_run: list[dict[str, Any]]
    agent_results: dict[str, Any]
    confidence_scores: dict[str, float]

    final_root_cause: str
    confidence_label: str
    insufficient_evidence: bool
    recommendations: list[str]
    final_report: str
    trace_log: list[dict[str, Any]]

