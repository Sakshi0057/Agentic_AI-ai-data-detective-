"""Generate deterministic synthetic business datasets and SQLite database
with planted root causes for AI Data Detective demos and evaluation.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR


def generate_primary_dataset(seed: int = 42) -> dict[str, pd.DataFrame]:
    """Generate a realistic 6-month (Jan–Jun 2026) business dataset where
    June total sales drop by ~25% primarily driven by Product Category A
    in the Online channel after a pricing/promotion change.
    """
    rng = np.random.default_rng(seed)
    months = ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06"]
    categories = ["Category A", "Category B", "Category C"]
    regions = ["North", "South", "East", "West"]
    channels = ["Online", "Retail", "Wholesale"]

    # Baseline monthly revenue per (category, region, channel)
    cat_base = {"Category A": 18000.0, "Category B": 9000.0, "Category C": 6000.0}
    reg_mult = {"North": 1.05, "South": 0.95, "East": 1.00, "West": 1.10}
    ch_mult = {"Online": 1.35, "Retail": 0.95, "Wholesale": 0.70}

    sales_rows = []
    customer_rows = []
    marketing_rows = []

    for month in months:
        for cat in categories:
            for reg in regions:
                for ch in channels:
                    base_rev = cat_base[cat] * reg_mult[reg] * ch_mult[ch]
                    noise = rng.normal(1.0, 0.015)

                    # Subtle steady baseline through May
                    mult = 1.0 * noise
                    if month == "2026-06":
                        # Planted primary root cause:
                        # Category A drops sharply (~-58% in Online, ~-30% in Retail) -> ~-25% total revenue
                        if cat == "Category A" and ch == "Online":
                            mult *= 0.42
                        elif cat == "Category A" and ch == "Retail":
                            mult *= 0.70
                        elif cat == "Category A" and ch == "Wholesale":
                            mult *= 0.78
                        elif reg == "West":
                            # Weak distractor: West region dips slightly (-7%)
                            mult *= 0.93
                        else:
                            mult *= 0.96

                    revenue = round(base_rev * mult, 2)
                    avg_order_val = 240.0 if cat == "Category A" else (130.0 if cat == "Category B" else 85.0)
                    if month == "2026-06" and cat == "Category A" and ch == "Online":
                        # Reflect 15% price hike but big drop in units sold
                        avg_order_val *= 1.15
                    units_sold = max(1, int(round(revenue / avg_order_val)))
                    orders = max(1, int(round(units_sold * rng.uniform(0.75, 0.90))))
                    sales_rows.append(
                        {
                            "month": month,
                            "product_category": cat,
                            "region": reg,
                            "channel": ch,
                            "revenue": revenue,
                            "units_sold": units_sold,
                            "orders": orders,
                            "avg_order_value": round(revenue / orders, 2),
                        }
                    )

        # Customer metrics per region & segment
        for reg in regions:
            for seg in ["Enterprise", "SMB", "Consumer"]:
                base_active = {"Enterprise": 180, "SMB": 620, "Consumer": 1450}[seg]
                active = int(round(base_active * reg_mult[reg] * rng.normal(1.0, 0.01)))
                churn_rate = 0.030
                repeat_rate = 0.64
                if month == "2026-06" and reg == "West":
                    churn_rate = 0.038
                    repeat_rate = 0.61
                elif month == "2026-06":
                    churn_rate = 0.032
                    repeat_rate = 0.63

                churned = int(round(active * churn_rate))
                new_cust = int(round(active * rng.uniform(0.035, 0.045)))
                customer_rows.append(
                    {
                        "month": month,
                        "region": reg,
                        "segment": seg,
                        "active_customers": active,
                        "new_customers": new_cust,
                        "churned_customers": churned,
                        "churn_rate_pct": round(churn_rate * 100, 2),
                        "repeat_purchase_pct": round(repeat_rate * 100, 2),
                    }
                )

        # Marketing metrics per channel & category
        for cat in categories:
            for ch in ["Online", "Retail"]:
                spend = 12000.0 if (cat == "Category A" and ch == "Online") else 6500.0
                traffic = int(round(spend * 4.2 * rng.normal(1.0, 0.02)))
                conv_rate = 0.038 if ch == "Online" else 0.052
                if month == "2026-06" and cat == "Category A" and ch == "Online":
                    # Traffic held steady, conversion fell due to price hike + shipping removal
                    conv_rate = 0.019
                leads = int(round(traffic * 0.14))
                conversions = int(round(traffic * conv_rate))
                marketing_rows.append(
                    {
                        "month": month,
                        "product_category": cat,
                        "channel": ch,
                        "ad_spend": round(spend * rng.normal(1.0, 0.02), 2),
                        "traffic": traffic,
                        "leads": leads,
                        "conversions": conversions,
                        "conversion_rate_pct": round((conversions / max(traffic, 1)) * 100, 2),
                    }
                )

    sales_df = pd.DataFrame(sales_rows)
    customers_df = pd.DataFrame(customer_rows)
    marketing_df = pd.DataFrame(marketing_rows)
    return {"sales": sales_df, "customers": customers_df, "marketing": marketing_df}


def generate_churn_scenario_dataset(seed: int = 99) -> pd.DataFrame:
    """Secondary synthetic dataset with a different planted root cause:
    In August 2026, revenue drops ~22% specifically due to SMB customer churn
    in the East region after a billing/support outage.
    """
    rng = np.random.default_rng(seed)
    months = ["2026-05", "2026-06", "2026-07", "2026-08"]
    regions = ["North", "South", "East", "West"]
    categories = ["Core SaaS", "Add-on Analytics"]

    rows = []
    for month in months:
        for reg in regions:
            for cat in categories:
                base = 42000.0 if cat == "Core SaaS" else 16000.0
                mult = rng.normal(1.0, 0.015)
                churn_pct = 2.8
                if month == "2026-08" and reg == "East":
                    mult *= 0.38
                    churn_pct = 18.5
                revenue = round(base * mult, 2)
                rows.append(
                    {
                        "month": month,
                        "region": reg,
                        "product_category": cat,
                        "channel": "Direct",
                        "revenue": revenue,
                        "units_sold": max(1, int(round(revenue / 200))),
                        "orders": max(1, int(round(revenue / 220))),
                        "churn_rate_pct": churn_pct,
                    }
                )
    return pd.DataFrame(rows)


def save_all() -> None:
    tables = generate_primary_dataset()
    tables["sales"].to_csv(DATA_DIR / "business_sales.csv", index=False)
    tables["customers"].to_csv(DATA_DIR / "customers.csv", index=False)
    tables["marketing"].to_csv(DATA_DIR / "marketing_campaigns.csv", index=False)

    churn_df = generate_churn_scenario_dataset()
    churn_df.to_csv(DATA_DIR / "scenario_east_churn.csv", index=False)

    db_path = DATA_DIR / "business_data.db"
    if db_path.exists():
        db_path.unlink()
    with sqlite3.connect(db_path) as conn:
        tables["sales"].to_sql("sales", conn, index=False, if_exists="replace")
        tables["customers"].to_sql("customers", conn, index=False, if_exists="replace")
        tables["marketing"].to_sql("marketing", conn, index=False, if_exists="replace")

    # Quick summary check
    s = tables["sales"]
    may_rev = s[s["month"] == "2026-05"]["revenue"].sum()
    jun_rev = s[s["month"] == "2026-06"]["revenue"].sum()
    pct = (jun_rev - may_rev) / may_rev * 100
    print(f"Generated datasets in {DATA_DIR}")
    print(f"May 2026 total revenue: ${may_rev:,.2f} | June 2026 total revenue: ${jun_rev:,.2f} ({pct:.2f}%)")


if __name__ == "__main__":
    save_all()
