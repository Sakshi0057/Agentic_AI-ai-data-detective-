"""Pandas & statistical data analysis tools for profiling, period detection,
dimension breakdowns, and anomaly checks.
"""

from __future__ import annotations

import re
from typing import Any, Optional

import numpy as np
import pandas as pd

MONTH_MAP = {
    "january": "01", "jan": "01",
    "february": "02", "feb": "02",
    "march": "03", "mar": "03",
    "april": "04", "apr": "04",
    "may": "05",
    "june": "06", "jun": "06",
    "july": "07", "jul": "07",
    "august": "08", "aug": "08",
    "september": "09", "sep": "09", "sept": "09",
    "october": "10", "oct": "10",
    "november": "11", "nov": "11",
    "december": "12", "dec": "12",
}


def detect_columns(df: pd.DataFrame, question: str = "") -> dict[str, Any]:
    """Infer time column, primary KPI column, and categorical breakdown dimensions."""
    cols = list(df.columns)
    lower_map = {c.lower(): c for c in cols}

    # Detect time/period column
    time_col = None
    for candidate in ["month", "period", "date", "week", "quarter", "year"]:
        if candidate in lower_map:
            time_col = lower_map[candidate]
            break
    if time_col is None:
        for c in cols:
            if "date" in c.lower() or "month" in c.lower() or "period" in c.lower():
                time_col = c
                break

    # Detect primary numeric KPI column based on user question or column priority
    numeric_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    q_lower = question.lower()
    kpi_col = None
    kpi_keywords = [
        ("churn", ["churn_rate_pct", "churned_customers", "churn", "churn_rate"]),
        ("conversion", ["conversion_rate_pct", "conversions", "conversion_rate"]),
        ("traffic", ["traffic", "sessions", "visits"]),
        ("sales", ["revenue", "sales", "amount", "gmv"]),
        ("revenue", ["revenue", "sales", "amount", "gmv"]),
        ("orders", ["orders", "units_sold", "quantity"]),
        ("customer", ["active_customers", "new_customers", "churn_rate_pct"]),
    ]
    for kw, prefs in kpi_keywords:
        if kw in q_lower:
            for p in prefs:
                if p in lower_map and lower_map[p] in numeric_cols:
                    kpi_col = lower_map[p]
                    break
            if kpi_col:
                break

    if kpi_col is None:
        for pref in ["revenue", "sales", "amount", "conversions", "churn_rate_pct", "units_sold", "orders"]:
            if pref in lower_map and lower_map[pref] in numeric_cols:
                kpi_col = lower_map[pref]
                break
    if kpi_col is None and numeric_cols:
        kpi_col = numeric_cols[0]

    # Categorical breakdown columns
    dim_cols = [
        c for c in cols
        if c != time_col
        and (
            pd.api.types.is_object_dtype(df[c])
            or pd.api.types.is_string_dtype(df[c])
            or isinstance(df[c].dtype, pd.CategoricalDtype)
        )
    ]
    return {
        "time_col": time_col,
        "kpi_col": kpi_col,
        "numeric_cols": numeric_cols,
        "dimension_cols": dim_cols,
    }


def profile_dataframe(df: pd.DataFrame, name: str = "dataset") -> dict[str, Any]:
    """Generate a thorough data quality and schema profile for a DataFrame."""
    missing_by_col = {col: int(df[col].isna().sum()) for col in df.columns if df[col].isna().sum() > 0}
    dtypes = {col: str(df[col].dtype) for col in df.columns}
    numeric_summary: dict[str, dict[str, float]] = {}
    for col in df.select_dtypes(include=[np.number]).columns:
        series = df[col].dropna()
        if not series.empty:
            numeric_summary[col] = {
                "sum": round(float(series.sum()), 2),
                "mean": round(float(series.mean()), 2),
                "min": round(float(series.min()), 2),
                "max": round(float(series.max()), 2),
            }

    categorical_summary: dict[str, list[str]] = {}
    for col in df.columns:
        if col not in numeric_summary and df[col].nunique() <= 25:
            categorical_summary[col] = [str(v) for v in sorted(df[col].dropna().unique())]

    return {
        "name": name,
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "column_names": list(df.columns),
        "dtypes": dtypes,
        "missing_values": missing_by_col,
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summary": numeric_summary,
        "categorical_values": categorical_summary,
    }


def resolve_target_and_baseline_periods(
    df: pd.DataFrame,
    time_col: str,
    question: str = "",
) -> tuple[Optional[str], Optional[str], list[str]]:
    """Determine target period (from question or latest) and immediate baseline period."""
    periods = sorted(str(v) for v in df[time_col].dropna().unique())
    if len(periods) < 2:
        return (periods[-1] if periods else None), None, periods

    q_lower = question.lower()
    target = None

    # Explicit YYYY-MM mention
    ym_match = re.search(r"\b(20\d{2}-\d{2})\b", q_lower)
    if ym_match and ym_match.group(1) in periods:
        target = ym_match.group(1)

    # Month name mention (e.g. "June" -> matches "-06")
    if target is None:
        for name, mm in MONTH_MAP.items():
            if re.search(rf"\b{name}\b", q_lower):
                matches = [p for p in periods if p.endswith(f"-{mm}") or p == name]
                if matches:
                    target = matches[-1]
                    break

    if target is None:
        target = periods[-1]

    idx = periods.index(target)
    baseline = periods[idx - 1] if idx > 0 else None
    return target, baseline, periods


def compute_kpi_change(
    df: pd.DataFrame,
    time_col: str,
    kpi_col: str,
    target_period: str,
    baseline_period: str,
    agg: str = "sum",
) -> dict[str, Any]:
    """Compare a KPI between baseline_period and target_period plus z-score vs prior history."""
    grouped = df.groupby(time_col)[kpi_col].agg(agg).sort_index()
    target_val = float(grouped.get(target_period, 0.0))
    baseline_val = float(grouped.get(baseline_period, 0.0))
    delta = target_val - baseline_val
    pct_change = (delta / baseline_val * 100.0) if baseline_val != 0 else 0.0

    prior = grouped.drop(labels=[target_period], errors="ignore")
    prior_mean = float(prior.mean()) if len(prior) > 0 else baseline_val
    prior_std = float(prior.std(ddof=0)) if len(prior) > 1 else 0.0
    z_score = ((target_val - prior_mean) / prior_std) if prior_std > 1e-9 else 0.0

    return {
        "kpi": kpi_col,
        "aggregation": agg,
        "target_period": target_period,
        "baseline_period": baseline_period,
        "target_value": round(target_val, 2),
        "baseline_value": round(baseline_val, 2),
        "delta": round(delta, 2),
        "pct_change": round(pct_change, 2),
        "prior_mean": round(prior_mean, 2),
        "z_score": round(z_score, 2),
        "series": {str(k): round(float(v), 2) for k, v in grouped.items()},
    }


def breakdown_by_dimension(
    df: pd.DataFrame,
    time_col: str,
    kpi_col: str,
    dimension: str,
    target_period: str,
    baseline_period: str,
    agg: str = "sum",
) -> list[dict[str, Any]]:
    """Break down period-over-period KPI change across each value of `dimension`
    and calculate each segment's share of total change (`contribution_to_delta_pct`).
    """
    sub = df[df[time_col].astype(str).isin([baseline_period, target_period])].copy()
    sub[time_col] = sub[time_col].astype(str)
    pivot = sub.pivot_table(index=dimension, columns=time_col, values=kpi_col, aggfunc=agg, fill_value=0.0)

    if baseline_period not in pivot.columns:
        pivot[baseline_period] = 0.0
    if target_period not in pivot.columns:
        pivot[target_period] = 0.0

    total_delta = float((pivot[target_period] - pivot[baseline_period]).sum())

    rows: list[dict[str, Any]] = []
    for seg, row in pivot.iterrows():
        base_v = float(row[baseline_period])
        targ_v = float(row[target_period])
        delta = targ_v - base_v
        pct_change = (delta / base_v * 100.0) if base_v != 0 else 0.0
        contrib = (delta / total_delta * 100.0) if abs(total_delta) > 1e-9 else 0.0
        rows.append(
            {
                "dimension": dimension,
                "segment": str(seg),
                "baseline_value": round(base_v, 2),
                "target_value": round(targ_v, 2),
                "delta": round(delta, 2),
                "pct_change": round(pct_change, 2),
                "contribution_to_delta_pct": round(contrib, 2),
            }
        )

    rows.sort(key=lambda r: abs(r["delta"]), reverse=True)
    return rows


def breakdown_two_dimensions(
    df: pd.DataFrame,
    time_col: str,
    kpi_col: str,
    dim1: str,
    dim2: str,
    target_period: str,
    baseline_period: str,
    agg: str = "sum",
) -> list[dict[str, Any]]:
    """Cross-dimensional breakdown (e.g., product_category x channel) to isolate interaction effects."""
    sub = df[df[time_col].astype(str).isin([baseline_period, target_period])].copy()
    sub[time_col] = sub[time_col].astype(str)
    pivot = sub.pivot_table(index=[dim1, dim2], columns=time_col, values=kpi_col, aggfunc=agg, fill_value=0.0)

    if baseline_period not in pivot.columns:
        pivot[baseline_period] = 0.0
    if target_period not in pivot.columns:
        pivot[target_period] = 0.0

    total_delta = float((pivot[target_period] - pivot[baseline_period]).sum())
    rows: list[dict[str, Any]] = []
    for (v1, v2), row in pivot.iterrows():
        base_v = float(row[baseline_period])
        targ_v = float(row[target_period])
        delta = targ_v - base_v
        pct_change = (delta / base_v * 100.0) if base_v != 0 else 0.0
        contrib = (delta / total_delta * 100.0) if abs(total_delta) > 1e-9 else 0.0
        rows.append(
            {
                dim1: str(v1),
                dim2: str(v2),
                "baseline_value": round(base_v, 2),
                "target_value": round(targ_v, 2),
                "delta": round(delta, 2),
                "pct_change": round(pct_change, 2),
                "contribution_to_delta_pct": round(contrib, 2),
            }
        )

    rows.sort(key=lambda r: abs(r["delta"]), reverse=True)
    return rows
