"""How the risk group's size, claims and loss ratio changed from year to year."""

import pandas as pd

from coral_bay.app.queries import run
from coral_bay.risk.frequency import RISK_AGE, RISK_VALUE, add_risk_group

# One row = one insured vehicle, on one policy, in one calendar year
HISTORY_SQL = """
WITH costs AS (
    SELECT policy_id, vehicle_id, loss_year AS year,
           count(*) AS claims, sum(incurred) AS incurred
    FROM gold.fact_claims
    WHERE line_of_business = 'motor'
    GROUP BY ALL
)
SELECT f.policy_id, f.vehicle_id, p.status, f.year, c.region, v.usage,
       c.gender, c.marital_status, c.income_band, c.occupation,
       f.driver_age_at_start AS driver_age,
       CAST(f.sum_insured AS DOUBLE) AS sum_insured,
       f.earned_exposure AS exposure,
       CAST(f.earned_premium AS DOUBLE) AS premium,
       CAST(coalesce(k.claims, 0) AS INTEGER) AS claims,
       CAST(coalesce(k.incurred, 0) AS DOUBLE) AS incurred
FROM gold.fact_premiums f
JOIN gold.dim_customer c USING (customer_id)
JOIN gold.dim_vehicle v ON v.vehicle_id = f.vehicle_id
JOIN gold.dim_policy p ON p.policy_id = f.policy_id
LEFT JOIN costs k
       ON k.policy_id = f.policy_id AND k.vehicle_id = f.vehicle_id AND k.year = f.year
WHERE f.line_of_business = 'motor'
  AND f.year BETWEEN 2024 AND 2026
  AND f.earned_exposure > 0
"""


def summarise(rows: pd.DataFrame) -> pd.DataFrame:
    """Total each year, with the risk group (1) and everyone else (0) kept apart."""
    out = (
        add_risk_group(rows)
        .groupby(["year", "risk_group"], as_index=False)[
            ["exposure", "claims", "premium", "incurred"]
        ]
        .sum()
    )
    return out.assign(
        claims_per_100=100 * out["claims"] / out["exposure"],
        loss_ratio=out["incurred"] / out["premium"],
    )


def risk_group_history() -> pd.DataFrame:
    return summarise(run(HISTORY_SQL))


def cause_rates(claims: pd.DataFrame, vehicles: pd.DataFrame) -> pd.DataFrame:
    """Claims per 100 vehicle-years by cause: the risk group against similar drivers.

    Similar drivers are as young, with cars worth as much, but in other regions.
    """

    def similar(df: pd.DataFrame) -> pd.DataFrame:
        return df[(df["driver_age"] < RISK_AGE) & (df["sum_insured"] >= RISK_VALUE)]

    exposure = similar(vehicles).groupby("risk_group")["exposure"].sum()
    counts = (
        similar(claims).groupby(["cause", "risk_group"]).size().unstack(fill_value=0)
    )
    rates = (100 * counts / exposure).reindex(columns=[1, 0])
    rates = rates.sort_values(1, ascending=False).reset_index()
    return rates.rename(columns={1: "risk_group", 0: "similar_drivers"})
