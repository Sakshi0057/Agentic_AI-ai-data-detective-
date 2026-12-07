"""Plotly chart generation helpers for AI Data Detective."""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def build_kpi_trend_chart(
    df: pd.DataFrame,
    time_col: str,
    kpi_col: str,
    target_period: Optional[str] = None,
    title: Optional[str] = None,
) -> go.Figure:
    """Line + marker chart showing overall KPI movement across periods."""
    grouped = df.groupby(time_col, as_index=False)[kpi_col].sum().sort_values(time_col)
    fig = px.line(
        grouped,
        x=time_col,
        y=kpi_col,
        markers=True,
        title=title or f"{kpi_col.replace('_', ' ').title()} Trend Over Time",
    )
    fig.update_traces(line=dict(width=3, color="#38BDF8"), marker=dict(size=9))

    if target_period and target_period in grouped[time_col].astype(str).values:
        target_row = grouped[grouped[time_col].astype(str) == str(target_period)].iloc[0]
        fig.add_trace(
            go.Scatter(
                x=[target_row[time_col]],
                y=[target_row[kpi_col]],
                mode="markers",
                marker=dict(size=14, color="#EF4444", line=dict(width=2, color="#FFFFFF")),
                name=f"Target ({target_period})",
            )
        )

    fig.update_layout(template="plotly_dark", height=360, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def build_dimension_delta_chart(
    breakdown_rows: list[dict[str, Any]],
    dimension_label: str,
    baseline_period: str,
    target_period: str,
) -> go.Figure:
    """Grouped bar chart comparing baseline vs target period across segments."""
    if not breakdown_rows:
        return go.Figure()
    df_b = pd.DataFrame(breakdown_rows)
    melted = df_b.melt(
        id_vars=["segment"],
        value_vars=["baseline_value", "target_value"],
        var_name="Period",
        value_name="Value",
    )
    melted["Period"] = melted["Period"].map(
        {"baseline_value": baseline_period, "target_value": target_period}
    )
    fig = px.bar(
        melted,
        x="segment",
        y="Value",
        color="Period",
        barmode="group",
        title=f"{dimension_label.replace('_', ' ').title()}: {baseline_period} vs {target_period}",
        color_discrete_map={baseline_period: "#64748B", target_period: "#3B82F6"},
    )
    fig.update_layout(template="plotly_dark", height=340, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def build_cross_impact_chart(
    cross_rows: list[dict[str, Any]],
    dim1: str,
    dim2: str,
    target_period: str,
) -> go.Figure:
    """Horizontal bar chart showing exact dollar/metric delta by dim1 x dim2."""
    if not cross_rows:
        return go.Figure()
    df_c = pd.DataFrame(cross_rows[:10]).copy()
    df_c["pair"] = df_c[dim1].astype(str) + " • " + df_c[dim2].astype(str)
    df_c = df_c.sort_values("delta", ascending=True)
    colors = ["#EF4444" if d < 0 else "#10B981" for d in df_c["delta"]]
    fig = go.Figure(
        go.Bar(
            x=df_c["delta"],
            y=df_c["pair"],
            orientation="h",
            marker_color=colors,
            text=[f"{d:+,.0f} ({p:+.1f}%)" for d, p in zip(df_c["delta"], df_c["pct_change"])],
            textposition="outside",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        title=f"Top Segment Drivers ({dim1} × {dim2}) in {target_period}",
        xaxis_title="Change vs Baseline",
        height=380,
        margin=dict(l=20, r=40, t=50, b=20),
    )
    return fig


def build_marketing_conversion_chart(
    marketing_df: pd.DataFrame,
    time_col: str = "month",
) -> go.Figure:
    """Chart conversion rate across months by category and channel."""
    if marketing_df.empty or "conversion_rate_pct" not in marketing_df.columns:
        return go.Figure()
    df_m = marketing_df.copy()
    if "product_category" in df_m.columns and "channel" in df_m.columns:
        df_m["series"] = df_m["product_category"].astype(str) + " (" + df_m["channel"].astype(str) + ")"
    else:
        df_m["series"] = "Overall"
    fig = px.line(
        df_m,
        x=time_col,
        y="conversion_rate_pct",
        color="series",
        markers=True,
        title="Marketing Conversion Rate (%) Over Time",
    )
    fig.update_layout(template="plotly_dark", height=340, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def build_customer_churn_chart(
    customers_df: pd.DataFrame,
    time_col: str = "month",
) -> go.Figure:
    """Chart average churn rate by region over time."""
    if customers_df.empty or "churn_rate_pct" not in customers_df.columns:
        return go.Figure()
    group_col = "region" if "region" in customers_df.columns else None
    if group_col:
        agg_df = customers_df.groupby([time_col, group_col], as_index=False)["churn_rate_pct"].mean()
        fig = px.line(agg_df, x=time_col, y="churn_rate_pct", color=group_col, markers=True, title="Customer Churn Rate (%) by Region")
    else:
        agg_df = customers_df.groupby(time_col, as_index=False)["churn_rate_pct"].mean()
        fig = px.line(agg_df, x=time_col, y="churn_rate_pct", markers=True, title="Customer Churn Rate (%)")
    fig.update_layout(template="plotly_dark", height=340, margin=dict(l=20, r=20, t=50, b=20))
    return fig

