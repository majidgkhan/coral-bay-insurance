"""Motor claim severity: how much does a claim cost? Then the pure premium.

Pure premium = claims per year x cost per claim: the basic cost of insuring a car,
before expenses and profit.

Run with:  uv run python -m coral_bay.risk.severity
"""

from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from coral_bay.app.queries import run
from coral_bay.risk.frequency import (
    RISK_GROUP_FORMULA,
    TEST_YEAR,
    add_bands,
    add_risk_group,
    fit_glm,
    predict,
)
from coral_bay.risk.history import HISTORY_SQL

# Chosen on 2025. Region was left out because it did not reduce the error.
# log(sum_insured): a car worth twice as much has claims costing almost twice as much.
SEVERITY_FORMULA = (
    "incurred ~ C(age_band) + np.log(sum_insured) + C(usage) + risk_group"
)

# One row = one claim, with the details of the car and driver at the time
CLAIMS_SQL = """
SELECT k.loss_year AS year, k.status, k.cause,
       CAST(k.incurred AS DOUBLE) AS incurred,
       f.driver_age_at_start AS driver_age,
       CAST(f.sum_insured AS DOUBLE) AS sum_insured,
       c.region, v.usage
FROM gold.fact_claims k
JOIN gold.fact_premiums f
  ON f.policy_id = k.policy_id AND f.vehicle_id = k.vehicle_id AND f.year = k.loss_year
JOIN gold.dim_customer c ON c.customer_id = f.customer_id
JOIN gold.dim_vehicle v ON v.vehicle_id = f.vehicle_id
WHERE k.line_of_business = 'motor'
  AND k.loss_year BETWEEN 2024 AND 2026
"""


def load_claims() -> pd.DataFrame:
    return add_risk_group(add_bands(run(CLAIMS_SQL)))


def load_vehicles() -> pd.DataFrame:
    """One row per insured vehicle and year, with its premium, claims and claims cost."""
    return add_risk_group(add_bands(run(HISTORY_SQL)))


def fit_severity(claims: pd.DataFrame):
    """Gamma GLM: the standard insurance model for the cost of one claim.

    Gamma needs costs above zero, so declined claims are left out here and
    brought back by costing_share. No offset: a row is a claim, not a period of time.
    """
    return smf.glm(
        SEVERITY_FORMULA,
        data=claims[claims["incurred"] > 0],
        family=sm.families.Gamma(sm.families.links.Log()),
    ).fit()


def costing_share(claims: pd.DataFrame) -> float:
    """Share of claims that cost anything. The rest were declined and cost 0."""
    return float((claims["incurred"] > 0).mean())


def gamma_deviance(actual, expected) -> float:
    """Average prediction error for costs. Lower is better."""
    ratio = np.asarray(actual, float) / np.asarray(expected, float)
    return float(2 * np.mean(ratio - 1 - np.log(ratio)))


def expected_cost(
    vehicles: pd.DataFrame, frequency, severity, share: float
) -> pd.Series:
    """Expected claims cost per row: claims x share that cost anything x cost each."""
    return predict(frequency, vehicles) * share * severity.predict(vehicles)


class Models(NamedTuple):
    """The three parts of the pure premium."""

    frequency: Any  # claims per year
    severity: Any  # cost of a claim that costs something
    share: float  # share of claims that cost something


def fit_models(claims: pd.DataFrame, vehicles: pd.DataFrame) -> Models:
    """Learn all three parts from the years before the test year."""
    past_claims = claims[claims["year"] < TEST_YEAR]
    return Models(
        fit_glm(vehicles[vehicles["year"] < TEST_YEAR], RISK_GROUP_FORMULA),
        fit_severity(past_claims),
        costing_share(past_claims),
    )


def estimate(
    models: Models, driver_age: int, sum_insured: float, region: str, usage: str
) -> dict:
    """Expected claims, cost per claim and pure premium for one car insured for a year."""
    car = pd.DataFrame(
        {
            "driver_age": [driver_age],
            "sum_insured": [float(sum_insured)],
            "region": [region],
            "usage": [usage],
            "exposure": [1.0],
        }
    )
    car = add_risk_group(add_bands(car))
    claims = float(predict(models.frequency, car).iloc[0])
    pure_premium = float(expected_cost(car, *models).iloc[0])
    return {
        "claims_per_year": claims,
        "cost_per_claim": pure_premium / claims,  # declined claims count as 0
        "pure_premium": pure_premium,
        "risk_group": bool(car["risk_group"].iloc[0]),
    }


def cost_table(vehicles: pd.DataFrame) -> pd.DataFrame:
    """Actual and expected cost and premium for the risk group (1) and the rest (0)."""
    out = vehicles.groupby("risk_group", as_index=False)[
        ["exposure", "premium", "incurred", "expected"]
    ].sum()
    return out.assign(
        actual_vs_expected=out["incurred"] / out["expected"],
        premium_per_year=out["premium"] / out["exposure"],
        pure_premium=out["expected"] / out["exposure"],
        expected_loss_ratio=out["expected"] / out["premium"],
    )


def severity_check(claims: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Learn from the earlier years, then compare cost per claim in the test year.

    Returns each model's error, and the average actual and expected cost for the
    risk group (1) and everyone else (0). Declined claims, which cost 0, are left out.
    """
    past = claims[claims["year"] < TEST_YEAR]
    test = claims[(claims["year"] == TEST_YEAR) & (claims["incurred"] > 0)]
    average = past.loc[past["incurred"] > 0, "incurred"].mean()
    test = test.assign(expected=fit_severity(past).predict(test))
    errors = {
        "Same cost for every claim": gamma_deviance(
            test["incurred"], np.full(len(test), average)
        ),
        "Severity GLM": gamma_deviance(test["incurred"], test["expected"]),
    }
    costs = test.groupby("risk_group", as_index=False).agg(
        claims=("incurred", "size"),
        actual=("incurred", "mean"),
        expected=("expected", "mean"),
    )
    return errors, costs


def price_check(claims: pd.DataFrame, vehicles: pd.DataFrame) -> pd.DataFrame:
    """Learn from the earlier years, then compare cost and premium in the test year."""
    now = vehicles[vehicles["year"] == TEST_YEAR]
    expected = expected_cost(now, *fit_models(claims, vehicles))
    return cost_table(now.assign(expected=expected))


def main() -> None:
    claims, vehicles = load_claims(), load_vehicles()
    errors, costs = severity_check(claims)
    print(f"Cost per claim on {TEST_YEAR}: error (lower is better)")
    for name, error in errors.items():
        print(f"  {name:<27}{error:.4f}")
    print("\nAverage cost per claim (1 = risk group)")
    print(costs.round(0).to_string(index=False))

    print(f"\nPure premium against real premium, {TEST_YEAR} (1 = risk group)")
    table = price_check(claims, vehicles).set_index("risk_group").T
    print(table.to_string(float_format=lambda x: f"{x:,.2f}"))


if __name__ == "__main__":
    main()
