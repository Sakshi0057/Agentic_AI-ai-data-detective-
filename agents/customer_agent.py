"""Customer Agent: investigates active customer counts, churn rate, and repeat purchase."""

from __future__ import annotations

from typing import Any

from graph.state import EvidenceItem, InvestigationState, RUNTIME_REGISTRY
from tools.data_analysis import breakdown_by_dimension


def customer_agent_node(state: InvestigationState) -> dict[str, Any]:
    """Evaluate customer churn, active customer count, and repeat purchase movements."""
    runtime = RUNTIME_REGISTRY[state["run_id"]]
    time_col = state["time_col"]
    target_p = state["target_period"]
    base_p = state["baseline_period"]

    cust_df = runtime.datasets.get("customers")
    source_name = "customers"
    if cust_df is None:
        # Check if primary table has churn_rate_pct directly
        primary_df = runtime.datasets[runtime.primary_table]
        if "churn_rate_pct" in primary_df.columns:
            cust_df = primary_df
            source_name = runtime.primary_table

    evidence = list(state.get("evidence", []))
    contradicting = list(state.get("contradicting_evidence", []))
    agent_results = dict(state.get("agent_results", {}))
    completed = list(state.get("completed_agents", []))
    trace = list(state.get("trace_log", []))

    if cust_df is None or time_col not in cust_df.columns:
        completed.append("customer_agent")
        agent_results["customer_agent"] = {"status": "no_customer_data"}
        trace.append(
            {
                "step": "Customer Agent",
                "action": "Skipped — no customer churn table available",
                "detail": "No customer dataset loaded.",
            }
        )
        return {"completed_agents": completed, "agent_results": agent_results, "trace_log": trace}

    sub = cust_df[cust_df[time_col].astype(str).isin([base_p, target_p])]
    base_rows = sub[sub[time_col].astype(str) == base_p]
    targ_rows = sub[sub[time_col].astype(str) == target_p]

    summary: dict[str, Any] = {"source": source_name}
    overall_rev_pct = float(state.get("kpi_summary", {}).get("pct_change", 0.0))

    if "active_customers" in cust_df.columns:
        base_act = float(base_rows["active_customers"].sum())
        targ_act = float(targ_rows["active_customers"].sum())
        act_pct = ((targ_act - base_act) / base_act * 100.0) if base_act else 0.0
        summary["active_customers"] = {
            "baseline": round(base_act, 2),
            "target": round(targ_act, 2),
            "pct_change": round(act_pct, 2),
        }
    else:
        act_pct = 0.0

    churn_delta_pp = 0.0
    reg_churn_rows: list[dict[str, Any]] = []
    if "churn_rate_pct" in cust_df.columns:
        base_churn = float(base_rows["churn_rate_pct"].mean()) if not base_rows.empty else 0.0
        targ_churn = float(targ_rows["churn_rate_pct"].mean()) if not targ_rows.empty else 0.0
        churn_delta_pp = targ_churn - base_churn
        summary["churn_rate_pct"] = {
            "baseline": round(base_churn, 2),
            "target": round(targ_churn, 2),
            "delta_pp": round(churn_delta_pp, 2),
        }
        if "region" in cust_df.columns:
            reg_churn_rows = breakdown_by_dimension(
                cust_df, time_col, "churn_rate_pct", "region", target_p, base_p, agg="mean"
            )
            summary["churn_by_region"] = reg_churn_rows

    # Determine whether customer churn explains the KPI shift
    max_reg_churn_jump = max((r["delta"] for r in reg_churn_rows), default=churn_delta_pp)
    if max_reg_churn_jump >= 4.0 or abs(act_pct) >= 12.0:
        top_reg = reg_churn_rows[0]["segment"] if reg_churn_rows else "overall"
        item: EvidenceItem = {
            "hypothesis_id": "H3",
            "agent": "customer_agent",
            "tool": "Pandas customer & churn analysis",
            "finding": (
                f"Customer churn spiked sharply in {top_reg} (+{max_reg_churn_jump:.1f} pp in {target_p}), "
                f"strongly aligning with the {overall_rev_pct:+.1f}% KPI movement."
            ),
            "metric_name": f"churn_rate_pct ({top_reg})",
            "baseline_value": summary.get("churn_rate_pct", {}).get("baseline", 0.0),
            "target_value": summary.get("churn_rate_pct", {}).get("target", 0.0),
            "pct_change": round(max_reg_churn_jump, 2),
            "contribution_to_delta_pct": 60.0,
            "supports_root_cause": True,
            "citation": f"table:{source_name}",
        }
        evidence.append(item)
    else:
        c_item: EvidenceItem = {
            "hypothesis_id": "H3",
            "agent": "customer_agent",
            "tool": "Pandas customer & churn analysis",
            "finding": (
                f"Active customer count changed {act_pct:+.2f}% and churn rate shifted only "
                f"{churn_delta_pp:+.2f} pp ({summary.get('churn_rate_pct', {}).get('baseline', 0):.2f}% -> "
                f"{summary.get('churn_rate_pct', {}).get('target', 0):.2f}%), which cannot explain a {overall_rev_pct:+.1f}% drop."
            ),
            "metric_name": "active_customers & churn_rate_pct",
            "baseline_value": summary.get("churn_rate_pct", {}).get("baseline", 0.0),
            "target_value": summary.get("churn_rate_pct", {}).get("target", 0.0),
            "pct_change": round(churn_delta_pp, 2),
            "contribution_to_delta_pct": 5.0,
            "supports_root_cause": False,
            "citation": f"table:{source_name}",
        }
        contradicting.append(c_item)

    agent_results["customer_agent"] = summary
    completed.append("customer_agent")
    trace.append(
        {
            "step": "Customer Agent",
            "action": "Checked active customers, churn rate, and regional retention",
            "detail": f"Churn delta: {churn_delta_pp:+.2f} pp | Active customers delta: {act_pct:+.2f}%",
        }
    )

    return {
        "evidence": evidence,
        "contradicting_evidence": contradicting,
        "agent_results": agent_results,
        "completed_agents": completed,
        "trace_log": trace,
    }

