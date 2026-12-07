"""End-to-end & unit evaluation tests for AI Data Detective (planted root causes + safety)."""

from __future__ import annotations

import pandas as pd
import pytest

from data.generate_sample_data import generate_churn_scenario_dataset, generate_primary_dataset
from graph.workflow import answer_followup, run_investigation
from rag.retriever import build_knowledge_base, retrieve_business_context
from tools.sql_tool import execute_sql_on_dataframes, validate_readonly_sql


def test_sql_safety_guardrails():
    """Verify read-only SELECT queries succeed while mutating SQL is blocked."""
    assert validate_readonly_sql("SELECT * FROM sales LIMIT 5") == "SELECT * FROM sales LIMIT 5"
    with pytest.raises(ValueError):
        validate_readonly_sql("DROP TABLE sales")
    with pytest.raises(ValueError):
        validate_readonly_sql("SELECT * FROM sales; DELETE FROM sales")

    df = pd.DataFrame({"region": ["North", "West"], "revenue": [100.0, 200.0]})
    out = execute_sql_on_dataframes({"sales": df}, "SELECT region, revenue FROM sales WHERE region = ?", ("West",))
    assert len(out) == 1
    assert float(out.iloc[0]["revenue"]) == 200.0


def test_rag_retrieves_june_pricing_report():
    """Verify RAG retrieves the June business report for Category A / pricing queries."""
    store = build_knowledge_base(docs_dir="documents")
    hits = retrieve_business_context(store, ["Category A Online pricing change June"])
    assert hits, "Expected RAG results from documents/"
    sources = [h["source"] for h in hits]
    assert "june_business_report.md" in sources


def test_planted_june_sales_drop_root_cause():
    """Planted Cause 1: June ~25% sales drop driven by Category A + Online pricing/promo change."""
    tables = generate_primary_dataset(seed=42)
    store = build_knowledge_base(docs_dir="documents")

    state = run_investigation(
        question="Why did our sales decrease by 25% in June?",
        datasets=tables,
        primary_table="sales",
        vector_store=store,
        provider="demo",
    )

    assert state["insufficient_evidence"] is False
    assert state["target_period"] == "2026-06"
    assert state["baseline_period"] == "2026-05"
    assert -30.0 <= state["kpi_summary"]["pct_change"] <= -20.0

    root_cause_lower = state["final_root_cause"].lower()
    assert "category a" in root_cause_lower
    assert "online" in root_cause_lower

    # Ensure customer churn & West region were caught as weak/ruled out
    contra_text = " ".join(c["finding"].lower() for c in state["contradicting_evidence"])
    assert "churn" in contra_text or "region" in contra_text
    assert state["confidence_label"] in {"High", "Medium"}

    # Stateful follow-up test
    followup = answer_followup("What should we investigate next?", state, provider="demo")
    assert "Recommended Next Steps" in followup


def test_planted_east_churn_scenario():
    """Planted Cause 2: August drop driven by East region churn spike."""
    churn_df = generate_churn_scenario_dataset(seed=99)
    store = build_knowledge_base(docs_dir="documents")

    state = run_investigation(
        question="Why did revenue drop in August?",
        datasets={"sales": churn_df},
        primary_table="sales",
        vector_store=store,
        provider="demo",
    )

    assert state["insufficient_evidence"] is False
    assert state["target_period"] == "2026-08"
    assert "east" in state["final_root_cause"].lower()


def test_insufficient_evidence_guardrail():
    """Safety: flat data with negligible movement must NOT invent a fake root cause."""
    flat_df = pd.DataFrame(
        {
            "month": ["2026-05", "2026-06"],
            "region": ["North", "North"],
            "revenue": [10000.0, 10050.0],
        }
    )
    state = run_investigation(
        question="Why did sales crash in June?",
        datasets={"sales": flat_df},
        primary_table="sales",
        provider="demo",
    )
    assert state["insufficient_evidence"] is True
    assert "insufficient" in state["final_root_cause"].lower()

