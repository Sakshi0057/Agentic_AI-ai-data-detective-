"""Sales / Data Analysis Agent: evaluates product, region, channel, and SQL evidence."""

from __future__ import annotations

from typing import Any

from graph.state import EvidenceItem, InvestigationState, RUNTIME_REGISTRY
from tools.data_analysis import (
    breakdown_by_dimension,
    breakdown_two_dimensions,
    detect_columns,
)
from tools.sql_tool import execute_sql_on_dataframes


def sales_agent_node(state: InvestigationState) -> dict[str, Any]:
    """Run dimensional & cross-dimensional Pandas + SQL breakdowns on the primary KPI table."""
    runtime = RUNTIME_REGISTRY[state["run_id"]]
    primary_name = runtime.primary_table
    df = runtime.datasets[primary_name]
    time_col = state["time_col"]
    kpi_col = state["kpi_name"]
    target_p = state["target_period"]
    base_p = state["baseline_period"]

    col_info = detect_columns(df, question=state["user_question"])
    dim_cols = col_info["dimension_cols"]
    agg = "mean" if "pct" in kpi_col.lower() or "rate" in kpi_col.lower() else "sum"

    breakdowns: dict[str, list[dict[str, Any]]] = {}
    for dim in dim_cols:
        breakdowns[dim] = breakdown_by_dimension(df, time_col, kpi_col, dim, target_p, base_p, agg=agg)

    # Cross-dimension interaction check (e.g. product_category x channel)
    cross_rows: list[dict[str, Any]] = []
    cross_dims: tuple[str, str] | None = None
    if len(dim_cols) >= 2:
        # Prefer product_category + channel if present
        d1 = next((d for d in dim_cols if "product" in d.lower() or "category" in d.lower()), dim_cols[0])
        d2 = next((d for d in dim_cols if d != d1 and "channel" in d.lower()), next(d for d in dim_cols if d != d1))
        cross_dims = (d1, d2)
        cross_rows = breakdown_two_dimensions(df, time_col, kpi_col, d1, d2, target_p, base_p, agg=agg)

    # Execute a safe read-only SQL verification query
    sql_logs = list(state.get("sql_queries_run", []))
    sql_rows: list[dict[str, Any]] = []
    if dim_cols:
        top_dim = dim_cols[0]
        sql = (
            f'SELECT "{top_dim}", "{time_col}", ROUND(SUM("{kpi_col}"), 2) AS total_{kpi_col} '
            f'FROM "{primary_name}" '
            f'WHERE "{time_col}" IN (?, ?) '
            f'GROUP BY "{top_dim}", "{time_col}" '
            f'ORDER BY "{top_dim}", "{time_col}"'
        )
        try:
            sql_df = execute_sql_on_dataframes(runtime.datasets, sql, params=(base_p, target_p))
            sql_rows = sql_df.to_dict(orient="records")
            sql_logs.append({"agent": "sales_agent", "query": sql, "params": [base_p, target_p], "rows": len(sql_rows)})
        except Exception as exc:
            sql_logs.append({"agent": "sales_agent", "query": sql, "error": str(exc)})

    evidence = list(state.get("evidence", []))
    contradicting = list(state.get("contradicting_evidence", []))

    overall_pct = float(state.get("kpi_summary", {}).get("pct_change", 0.0))
    overall_neg = overall_pct < 0

    # Evaluate each dimension's top mover
    for dim, rows in breakdowns.items():
        if not rows:
            continue
        top = rows[0]
        contrib = float(top["contribution_to_delta_pct"])
        pct = float(top["pct_change"])
        same_direction = (pct < 0 and overall_neg) or (pct > 0 and not overall_neg)

        if same_direction and contrib >= 35.0 and abs(pct) >= 15.0:
            item: EvidenceItem = {
                "hypothesis_id": "H1" if "product" in dim.lower() or "category" in dim.lower() or "channel" in dim.lower() else "H2",
                "agent": "sales_agent",
                "tool": "Pandas breakdown_by_dimension + SQL",
                "finding": (
                    f"In {dim}='{top['segment']}', {kpi_col} changed by {pct:+.1f}% "
                    f"({top['baseline_value']:,.2f} -> {top['target_value']:,.2f}), accounting for "
                    f"{contrib:.1f}% of the total {kpi_col} delta."
                ),
                "metric_name": f"{dim}:{top['segment']}",
                "baseline_value": float(top["baseline_value"]),
                "target_value": float(top["target_value"]),
                "pct_change": pct,
                "contribution_to_delta_pct": contrib,
                "supports_root_cause": True,
                "citation": f"table:{primary_name}",
            }
            evidence.append(item)
        else:
            c_item: EvidenceItem = {
                "hypothesis_id": "H2" if "region" in dim.lower() else "H1",
                "agent": "sales_agent",
                "tool": "Pandas breakdown_by_dimension",
                "finding": (
                    f"{dim}='{top['segment']}' moved {pct:+.1f}% "
                    f"({top['baseline_value']:,.2f} -> {top['target_value']:,.2f}), contributing only "
                    f"{contrib:.1f}% of total change — not sufficient alone as primary driver."
                ),
                "metric_name": f"{dim}:{top['segment']}",
                "baseline_value": float(top["baseline_value"]),
                "target_value": float(top["target_value"]),
                "pct_change": pct,
                "contribution_to_delta_pct": contrib,
                "supports_root_cause": False,
                "citation": f"table:{primary_name}",
            }
            contradicting.append(c_item)

    if cross_rows and cross_dims:
        top_cross = cross_rows[0]
        d1, d2 = cross_dims
        if float(top_cross["contribution_to_delta_pct"]) >= 30.0:
            evidence.append(
                {
                    "hypothesis_id": "H1",
                    "agent": "sales_agent",
                    "tool": "Pandas breakdown_two_dimensions",
                    "finding": (
                        f"Cross-segment hotspot {d1}='{top_cross[d1]}' × {d2}='{top_cross[d2]}' "
                        f"shifted {top_cross['pct_change']:+.1f}% ({top_cross['baseline_value']:,.2f} -> "
                        f"{top_cross['target_value']:,.2f}), explaining {top_cross['contribution_to_delta_pct']:.1f}% of total delta."
                    ),
                    "metric_name": f"{top_cross[d1]} x {top_cross[d2]}",
                    "baseline_value": float(top_cross["baseline_value"]),
                    "target_value": float(top_cross["target_value"]),
                    "pct_change": float(top_cross["pct_change"]),
                    "contribution_to_delta_pct": float(top_cross["contribution_to_delta_pct"]),
                    "supports_root_cause": True,
                    "citation": f"table:{primary_name}",
                }
            )

    agent_results = dict(state.get("agent_results", {}))
    agent_results["sales_agent"] = {
        "breakdowns": breakdowns,
        "cross_dims": list(cross_dims) if cross_dims else [],
        "cross_breakdown": cross_rows[:10],
        "sql_verification": sql_rows[:12],
    }

    completed = list(state.get("completed_agents", []))
    completed.append("sales_agent")

    trace = list(state.get("trace_log", []))
    trace.append(
        {
            "step": "Sales/Data Agent",
            "action": f"Analyzed {len(breakdowns)} dimensions + cross-segment impact + SQL verification",
            "detail": f"Top cross-segment: {cross_rows[0] if cross_rows else 'N/A'}",
        }
    )

    return {
        "evidence": evidence,
        "contradicting_evidence": contradicting,
        "sql_queries_run": sql_logs,
        "agent_results": agent_results,
        "completed_agents": completed,
        "trace_log": trace,
    }

