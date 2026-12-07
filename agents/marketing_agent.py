"""Marketing Agent: investigates ad spend, traffic, leads, and conversion rates."""

from __future__ import annotations

from typing import Any

from graph.state import EvidenceItem, InvestigationState, RUNTIME_REGISTRY
from tools.data_analysis import breakdown_two_dimensions


def marketing_agent_node(state: InvestigationState) -> dict[str, Any]:
    """Analyze marketing funnel metrics across baseline and target periods."""
    runtime = RUNTIME_REGISTRY[state["run_id"]]
    time_col = state["time_col"]
    target_p = state["target_period"]
    base_p = state["baseline_period"]

    mkt_df = runtime.datasets.get("marketing")
    evidence = list(state.get("evidence", []))
    contradicting = list(state.get("contradicting_evidence", []))
    agent_results = dict(state.get("agent_results", {}))
    completed = list(state.get("completed_agents", []))
    trace = list(state.get("trace_log", []))

    if mkt_df is None or time_col not in mkt_df.columns:
        completed.append("marketing_agent")
        agent_results["marketing_agent"] = {"status": "no_marketing_data"}
        trace.append(
            {
                "step": "Marketing Agent",
                "action": "Skipped — no marketing campaign table available",
                "detail": "No marketing dataset loaded.",
            }
        )
        return {"completed_agents": completed, "agent_results": agent_results, "trace_log": trace}

    sub = mkt_df[mkt_df[time_col].astype(str).isin([base_p, target_p])]
    base_rows = sub[sub[time_col].astype(str) == base_p]
    targ_rows = sub[sub[time_col].astype(str) == target_p]

    base_spend = float(base_rows["ad_spend"].sum()) if "ad_spend" in mkt_df.columns else 0.0
    targ_spend = float(targ_rows["ad_spend"].sum()) if "ad_spend" in mkt_df.columns else 0.0
    spend_pct = ((targ_spend - base_spend) / base_spend * 100.0) if base_spend else 0.0

    base_traffic = float(base_rows["traffic"].sum()) if "traffic" in mkt_df.columns else 0.0
    targ_traffic = float(targ_rows["traffic"].sum()) if "traffic" in mkt_df.columns else 0.0
    traffic_pct = ((targ_traffic - base_traffic) / base_traffic * 100.0) if base_traffic else 0.0

    conv_breakdown: list[dict[str, Any]] = []
    if {"product_category", "channel", "conversion_rate_pct"}.issubset(mkt_df.columns):
        conv_breakdown = breakdown_two_dimensions(
            mkt_df,
            time_col,
            "conversion_rate_pct",
            "product_category",
            "channel",
            target_p,
            base_p,
            agg="mean",
        )

    # Check if top-of-funnel spend/traffic collapsed vs bottom-of-funnel conversion
    if abs(spend_pct) < 10.0 and abs(traffic_pct) < 10.0:
        contradicting.append(
            {
                "hypothesis_id": "H4",
                "agent": "marketing_agent",
                "tool": "Pandas marketing funnel analysis",
                "finding": (
                    f"Top-of-funnel marketing did NOT collapse: ad spend changed {spend_pct:+.1f}% "
                    f"and traffic changed {traffic_pct:+.1f}% between {base_p} and {target_p}."
                ),
                "metric_name": "ad_spend & traffic",
                "baseline_value": round(base_traffic, 2),
                "target_value": round(targ_traffic, 2),
                "pct_change": round(traffic_pct, 2),
                "contribution_to_delta_pct": 0.0,
                "supports_root_cause": False,
                "citation": "table:marketing",
            }
        )
    else:
        evidence.append(
            {
                "hypothesis_id": "H4",
                "agent": "marketing_agent",
                "tool": "Pandas marketing funnel analysis",
                "finding": f"Ad spend shifted {spend_pct:+.1f}% and traffic shifted {traffic_pct:+.1f}%.",
                "metric_name": "ad_spend & traffic",
                "baseline_value": round(base_traffic, 2),
                "target_value": round(targ_traffic, 2),
                "pct_change": round(traffic_pct, 2),
                "contribution_to_delta_pct": 40.0,
                "supports_root_cause": True,
                "citation": "table:marketing",
            }
        )

    # Check specific category x channel conversion collapse
    if conv_breakdown:
        worst = min(conv_breakdown, key=lambda r: r["pct_change"])
        if worst["pct_change"] <= -25.0:
            evidence.append(
                {
                    "hypothesis_id": "H4",
                    "agent": "marketing_agent",
                    "tool": "Pandas conversion funnel analysis",
                    "finding": (
                        f"Checkout conversion rate for {worst['product_category']} ({worst['channel']}) "
                        f"collapsed {worst['pct_change']:+.1f}% ({worst['baseline_value']:.2f}% -> {worst['target_value']:.2f}%), "
                        f"even though traffic stayed stable."
                    ),
                    "metric_name": f"conversion_rate:{worst['product_category']} ({worst['channel']})",
                    "baseline_value": float(worst["baseline_value"]),
                    "target_value": float(worst["target_value"]),
                    "pct_change": float(worst["pct_change"]),
                    "contribution_to_delta_pct": 55.0,
                    "supports_root_cause": True,
                    "citation": "table:marketing",
                }
            )

    agent_results["marketing_agent"] = {
        "ad_spend": {"baseline": round(base_spend, 2), "target": round(targ_spend, 2), "pct_change": round(spend_pct, 2)},
        "traffic": {"baseline": round(base_traffic, 2), "target": round(targ_traffic, 2), "pct_change": round(traffic_pct, 2)},
        "conversion_breakdown": conv_breakdown,
    }
    completed.append("marketing_agent")
    trace.append(
        {
            "step": "Marketing Agent",
            "action": "Checked ad spend, traffic, and category/channel conversion rates",
            "detail": f"Spend {spend_pct:+.1f}%, Traffic {traffic_pct:+.1f}%, Top conv shift: {conv_breakdown[0] if conv_breakdown else 'N/A'}",
        }
    )

    return {
        "evidence": evidence,
        "contradicting_evidence": contradicting,
        "agent_results": agent_results,
        "completed_agents": completed,
        "trace_log": trace,
    }

