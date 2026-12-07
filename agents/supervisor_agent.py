"""Supervisor Agent: profiles data, generates hypotheses, and routes tasks."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from graph.state import HypothesisItem, InvestigationState, RUNTIME_REGISTRY
from tools.data_analysis import (
    compute_kpi_change,
    detect_columns,
    profile_dataframe,
    resolve_target_and_baseline_periods,
)


def _generate_llm_hypotheses(
    llm: Any,
    question: str,
    kpi_summary: dict[str, Any],
    profile: dict[str, Any],
    available_sources: list[str],
) -> list[HypothesisItem] | None:
    """Ask the configured LLM to propose structured, testable hypotheses."""
    prompt = f"""You are a Senior Business Data Detective Supervisor.
User Question: {question}
Primary KPI Summary: {json.dumps({k: v for k, v in kpi_summary.items() if k != 'series'})}
Dataset Columns: {profile.get('column_names', [])}
Categorical Values: {json.dumps(profile.get('categorical_values', {}))}
Available Tables: {available_sources}

Return ONLY a JSON array of 3 to 4 testable hypotheses. Each object must have:
- "id": "H1", "H2", ...
- "title": concise hypothesis statement
- "target_agent": one of ["sales_agent", "customer_agent", "marketing_agent"]
- "dimension_hint": column or segment to test
- "rationale": 1-sentence reason to test it
"""
    try:
        resp = llm.invoke(
            [
                SystemMessage(content="Output valid JSON only. No markdown fences."),
                HumanMessage(content=prompt),
            ]
        )
        raw = str(resp.content).strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
        parsed = json.loads(raw)
        if isinstance(parsed, list) and parsed:
            items: list[HypothesisItem] = []
            for idx, item in enumerate(parsed[:4], start=1):
                agent = str(item.get("target_agent", "sales_agent"))
                if agent not in {"sales_agent", "customer_agent", "marketing_agent"}:
                    agent = "sales_agent"
                items.append(
                    {
                        "id": str(item.get("id", f"H{idx}")),
                        "title": str(item.get("title", "Investigate segment change")),
                        "target_agent": agent,
                        "dimension_hint": str(item.get("dimension_hint", "")),
                        "rationale": str(item.get("rationale", "")),
                        "status": "pending",
                        "confidence": 0.0,
                    }
                )
            return items
    except Exception:
        return None
    return None


def _default_hypotheses(
    available_sources: list[str],
    dim_cols: list[str],
    kpi_name: str,
    target_period: str,
) -> list[HypothesisItem]:
    """Deterministic fallback hypotheses covering product, region, channel, customer, and marketing."""
    hyps: list[HypothesisItem] = []
    if any("product" in c.lower() or "category" in c.lower() for c in dim_cols):
        hyps.append(
            {
                "id": "H1",
                "title": f"A specific product category or channel drove the {kpi_name} change in {target_period}.",
                "target_agent": "sales_agent",
                "dimension_hint": "product_category / channel",
                "rationale": "Sharp KPI shifts frequently originate in one product line or sales channel.",
                "status": "pending",
                "confidence": 0.0,
            }
        )
    if any("region" in c.lower() for c in dim_cols):
        hyps.append(
            {
                "id": f"H{len(hyps) + 1}",
                "title": f"Regional underperformance explains the overall {kpi_name} movement in {target_period}.",
                "target_agent": "sales_agent",
                "dimension_hint": "region",
                "rationale": "Localized operational or courier issues can depress one geographic region.",
                "status": "pending",
                "confidence": 0.0,
            }
        )
    if "customers" in available_sources or any("churn" in c.lower() for c in dim_cols):
        hyps.append(
            {
                "id": f"H{len(hyps) + 1}",
                "title": "Elevated customer churn or falling active customer count reduced revenue.",
                "target_agent": "customer_agent",
                "dimension_hint": "churn_rate_pct",
                "rationale": "Loss of active or repeat customers directly compresses recurring sales.",
                "status": "pending",
                "confidence": 0.0,
            }
        )
    if "marketing" in available_sources:
        hyps.append(
            {
                "id": f"H{len(hyps) + 1}",
                "title": "Marketing ad spend, traffic, or conversion rate deteriorated in the target period.",
                "target_agent": "marketing_agent",
                "dimension_hint": "conversion_rate_pct",
                "rationale": "Funnel drop-offs or reduced paid acquisition can cause sudden demand drops.",
                "status": "pending",
                "confidence": 0.0,
            }
        )
    if not hyps:
        hyps.append(
            {
                "id": "H1",
                "title": f"Segmented breakdown explains the {kpi_name} variation in {target_period}.",
                "target_agent": "sales_agent",
                "dimension_hint": dim_cols[0] if dim_cols else "",
                "rationale": "Inspect available dimensions for concentrated shifts.",
                "status": "pending",
                "confidence": 0.0,
            }
        )
    return hyps


def supervisor_plan_node(state: InvestigationState) -> dict[str, Any]:
    """Profile datasets, detect KPI movement, generate hypotheses, and build the routing queue."""
    runtime = RUNTIME_REGISTRY[state["run_id"]]
    question = state["user_question"]
    primary_name = runtime.primary_table
    df = runtime.datasets[primary_name]

    col_info = detect_columns(df, question=question)
    time_col = col_info["time_col"]
    kpi_col = col_info["kpi_col"]
    dim_cols = col_info["dimension_cols"]

    profiles = {name: profile_dataframe(tbl, name=name) for name, tbl in runtime.datasets.items()}
    primary_profile = profiles[primary_name]
    available_sources = list(runtime.datasets.keys())

    trace = list(state.get("trace_log", []))

    if not time_col or not kpi_col:
        trace.append(
            {
                "step": "Supervisor",
                "action": "Data profiling failed to find time or numeric KPI column",
                "detail": f"Columns: {list(df.columns)}",
            }
        )
        return {
            "available_data_sources": available_sources,
            "data_profile": profiles,
            "kpi_name": kpi_col or "unknown",
            "time_col": time_col or "unknown",
            "target_period": "unknown",
            "baseline_period": "unknown",
            "kpi_summary": {},
            "hypotheses": [],
            "investigation_plan": ["Unable to detect time/KPI columns for period comparison."],
            "investigation_tasks": [],
            "completed_agents": [],
            "insufficient_evidence": True,
            "next_agent": "root_cause_agent",
            "trace_log": trace,
        }

    target_period, baseline_period, periods = resolve_target_and_baseline_periods(df, time_col, question)
    if not target_period or not baseline_period:
        trace.append(
            {
                "step": "Supervisor",
                "action": "Insufficient time periods for comparison",
                "detail": f"Found periods: {periods}",
            }
        )
        return {
            "available_data_sources": available_sources,
            "data_profile": profiles,
            "kpi_name": kpi_col,
            "time_col": time_col,
            "target_period": target_period or "unknown",
            "baseline_period": baseline_period or "unknown",
            "kpi_summary": {},
            "hypotheses": [],
            "investigation_plan": ["Dataset requires at least two time periods to compare KPI change."],
            "investigation_tasks": [],
            "completed_agents": [],
            "insufficient_evidence": True,
            "next_agent": "root_cause_agent",
            "trace_log": trace,
        }

    agg = "mean" if "pct" in kpi_col.lower() or "rate" in kpi_col.lower() else "sum"
    kpi_summary = compute_kpi_change(df, time_col, kpi_col, target_period, baseline_period, agg=agg)

    hyps = None
    if runtime.llm is not None:
        hyps = _generate_llm_hypotheses(runtime.llm, question, kpi_summary, primary_profile, available_sources)
    if hyps is None:
        hyps = _default_hypotheses(available_sources, dim_cols, kpi_col, target_period)

    # Queue unique specialist agents needed
    tasks: list[str] = ["sales_agent"]
    if "customers" in runtime.datasets or any("churn" in c.lower() for c in df.columns):
        tasks.append("customer_agent")
    if "marketing" in runtime.datasets or any("conversion" in c.lower() or "traffic" in c.lower() for c in df.columns):
        tasks.append("marketing_agent")

    plan = [
        f"Profiled {len(available_sources)} table(s); primary table '{primary_name}' ({len(df)} rows).",
        f"Detected KPI '{kpi_col}' change from {baseline_period} ({kpi_summary['baseline_value']:,.2f}) to {target_period} ({kpi_summary['target_value']:,.2f}) -> {kpi_summary['pct_change']:+.2f}%.",
        f"Generated {len(hyps)} candidate hypotheses to test across specialist agents: {', '.join(tasks)}.",
    ]

    trace.append(
        {
            "step": "Supervisor (Plan)",
            "action": f"Detected {kpi_col} {kpi_summary['pct_change']:+.2f}% ({baseline_period} -> {target_period})",
            "detail": f"Queued agents: {tasks} | Hypotheses: {[h['id'] + ': ' + h['title'] for h in hyps]}",
        }
    )

    return {
        "available_data_sources": available_sources,
        "data_profile": profiles,
        "kpi_name": kpi_col,
        "time_col": time_col,
        "target_period": target_period,
        "baseline_period": baseline_period,
        "kpi_summary": kpi_summary,
        "hypotheses": hyps,
        "investigation_plan": plan,
        "investigation_tasks": tasks,
        "completed_agents": [],
        "iteration_count": 0,
        "max_iterations": state.get("max_iterations", 5),
        "evidence": [],
        "contradicting_evidence": [],
        "rag_context": [],
        "sql_queries_run": [],
        "agent_results": {},
        "confidence_scores": {},
        "insufficient_evidence": False,
        "next_agent": tasks[0],
        "trace_log": trace,
    }


def supervisor_router_node(state: InvestigationState) -> dict[str, Any]:
    """Decide the next specialist agent or advance to root-cause synthesis."""
    remaining = list(state.get("investigation_tasks", []))
    completed = list(state.get("completed_agents", []))
    iteration = int(state.get("iteration_count", 0)) + 1
    max_iter = int(state.get("max_iterations", 6))
    trace = list(state.get("trace_log", []))

    pending = [t for t in remaining if t not in completed]
    if pending and iteration <= max_iter:
        nxt = pending[0]
        trace.append(
            {
                "step": "Supervisor (Route)",
                "action": f"Routing investigation to {nxt}",
                "detail": f"Remaining queue: {pending}",
            }
        )
        return {"next_agent": nxt, "iteration_count": iteration, "trace_log": trace}

    trace.append(
        {
            "step": "Supervisor (Route)",
            "action": "All specialist investigations complete -> routing to root_cause_agent",
            "detail": f"Completed agents: {completed}",
        }
    )
    return {"next_agent": "root_cause_agent", "iteration_count": iteration, "trace_log": trace}

