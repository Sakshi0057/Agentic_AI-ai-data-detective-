"""Evaluation harness for AI Data Detective (Section 16 & 17 of Project Blueprint).

Runs deterministic planted-cause scenarios and reports accuracy, contradiction
handling, RAG grounding, reproducibility, and execution latency.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from data.generate_sample_data import generate_churn_scenario_dataset, generate_primary_dataset
from graph.workflow import run_investigation
from rag.retriever import build_knowledge_base


def run_evaluation() -> dict:
    store = build_knowledge_base(docs_dir=ROOT / "documents")
    results = []

    # Case 1: June -25% Sales Drop (Planted: Category A + Online + RAG pricing report)
    t0 = time.perf_counter()
    tables_1 = generate_primary_dataset(seed=42)
    s1 = run_investigation(
        question="Why did our sales decrease by 25% in June?",
        datasets=tables_1,
        primary_table="sales",
        vector_store=store,
        provider="demo",
    )
    dt1 = round(time.perf_counter() - t0, 3)
    rc1 = s1.get("final_root_cause", "").lower()
    case1_pass = (
        not s1.get("insufficient_evidence", True)
        and "category a" in rc1
        and "online" in rc1
        and len(s1.get("contradicting_evidence", [])) >= 1
        and any("june_business_report.md" in r.get("source", "") for r in s1.get("rag_context", []))
    )
    results.append(
        {
            "case": "Planted June Sales Drop (-25%)",
            "passed": case1_pass,
            "kpi_pct_change": s1.get("kpi_summary", {}).get("pct_change"),
            "confidence": s1.get("confidence_label"),
            "supporting_count": len(s1.get("evidence", [])),
            "ruled_out_count": len(s1.get("contradicting_evidence", [])),
            "rag_hits": len(s1.get("rag_context", [])),
            "latency_sec": dt1,
        }
    )

    # Case 2: August East Churn Spike
    t0 = time.perf_counter()
    churn_df = generate_churn_scenario_dataset(seed=99)
    s2 = run_investigation(
        question="Why did revenue drop in August?",
        datasets={"sales": churn_df},
        primary_table="sales",
        vector_store=store,
        provider="demo",
    )
    dt2 = round(time.perf_counter() - t0, 3)
    rc2 = s2.get("final_root_cause", "").lower()
    case2_pass = not s2.get("insufficient_evidence", True) and "east" in rc2
    results.append(
        {
            "case": "Planted August East Churn Spike",
            "passed": case2_pass,
            "kpi_pct_change": s2.get("kpi_summary", {}).get("pct_change"),
            "confidence": s2.get("confidence_label"),
            "supporting_count": len(s2.get("evidence", [])),
            "ruled_out_count": len(s2.get("contradicting_evidence", [])),
            "rag_hits": len(s2.get("rag_context", [])),
            "latency_sec": dt2,
        }
    )

    # Case 3: Insufficient Evidence Safety Guardrail
    t0 = time.perf_counter()
    flat_df = pd.DataFrame(
        {"month": ["2026-05", "2026-06"], "region": ["North", "North"], "revenue": [10000.0, 10040.0]}
    )
    s3 = run_investigation(
        question="Why did sales fall in June?",
        datasets={"sales": flat_df},
        primary_table="sales",
        provider="demo",
    )
    dt3 = round(time.perf_counter() - t0, 3)
    case3_pass = bool(s3.get("insufficient_evidence", False))
    results.append(
        {
            "case": "Insufficient Evidence Guardrail",
            "passed": case3_pass,
            "kpi_pct_change": s3.get("kpi_summary", {}).get("pct_change"),
            "confidence": s3.get("confidence_label"),
            "supporting_count": len(s3.get("evidence", [])),
            "ruled_out_count": len(s3.get("contradicting_evidence", [])),
            "rag_hits": 0,
            "latency_sec": dt3,
        }
    )

    summary = {
        "total_cases": len(results),
        "passed_cases": sum(1 for r in results if r["passed"]),
        "cases": results,
    }
    out_path = ROOT / "outputs" / "evaluation_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_evaluation()

