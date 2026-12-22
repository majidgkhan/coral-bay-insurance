"""Read-only queries on the gold layer, used by the Streamlit app.

Each query opens its own short-lived, read-only connection and closes it when done.
Sharing one connection across page refreshes breaks when two queries overlap.
"""

import os
from pathlib import Path

import duckdb
import pandas as pd

DEFAULT_WAREHOUSE = Path("data/warehouse/coral_bay.duckdb")


def warehouse_path() -> Path:
    """The warehouse file; CORAL_BAY_WAREHOUSE can point elsewhere (used by the tests)."""
    return Path(os.environ.get("CORAL_BAY_WAREHOUSE", DEFAULT_WAREHOUSE))


def run(sql: str, params: list | None = None) -> pd.DataFrame:
    """Run one query read-only and return every row as a DataFrame."""
    with duckdb.connect(str(warehouse_path()), read_only=True) as con:
        return con.execute(sql, params or []).df()


def loss_ratio_by_line_year() -> pd.DataFrame:
    return run("SELECT * FROM gold.loss_ratio_by_line_year")


def years() -> list[int]:
    df = run(
        "SELECT DISTINCT year FROM gold.loss_ratio_by_line_year ORDER BY year DESC"
    )
    return [int(y) for y in df["year"]]


def kpis(year: int) -> dict:
    """Headline numbers for one year, all lines together."""
    prem = run(
        "SELECT coalesce(sum(earned_premium), 0) AS earned, count(DISTINCT policy_id) AS policies "
        "FROM gold.fact_premiums WHERE year = ?",
        [year],
    ).iloc[0]
    clm = run(
        "SELECT count(*) AS claims, coalesce(sum(incurred), 0) AS incurred "
        "FROM gold.fact_claims WHERE loss_year = ?",
        [year],
    ).iloc[0]
    earned, incurred = float(prem["earned"]), float(clm["incurred"])
    return {
        "earned_premium": earned,
        "incurred": incurred,
        "loss_ratio": incurred / earned if earned else None,
        "claims": int(clm["claims"]),
        "policies": int(prem["policies"]),
    }


def claims_by_month() -> pd.DataFrame:
    return run(
        """SELECT strftime(loss_date, '%Y-%m') AS month, line_of_business, count(*) AS claims
           FROM gold.fact_claims GROUP BY ALL ORDER BY month"""
    )
