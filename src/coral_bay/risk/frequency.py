"""Motor claim frequency model: which customers are likely to claim, and how often?

Run with:  uv run python -m coral_bay.risk.frequency
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from coral_bay.app.queries import run

TEST_YEAR = 2026  # train on earlier years, test on this one, as insurers do

AGE_BANDS = [0, 21, 25, 30, 40, 50, 60, 70, 200]
VALUE_BANDS = [0, 100_000, 200_000, 300_000, 400_000, float("inf")]

FORMULA = "claims ~ C(age_band) + C(value_band) + C(region) + C(usage)"
# "*" instead of "+": the effect of age may now be different for each car value band
INTERACTION_FORMULA = "claims ~ C(age_band) * C(value_band) + C(region) + C(usage)"
# One extra effect for young drivers with expensive cars in three regions (see add_risk_group)
RISK_GROUP_FORMULA = FORMULA + " + risk_group"
# These had the highest actual vs expected claims for that kind of driver, in 2024 as in 2026
RISK_REGIONS = ["Tunapuna-Piarco", "San Juan-Laventille", "Chaguanas"]
RISK_AGE = 25  # younger than this
# This car value or more. Learning from 2024, it predicted 2025 best of seven limits tried
RISK_VALUE = 250_000

# One row = one insured vehicle, on one policy, in one calendar year.
# Claims are counted first and joined second, so vehicles with no claims are kept as 0.
TABLE_SQL = """
WITH counted AS (
    SELECT policy_id, vehicle_id, loss_year AS year, count(*) AS claims
    FROM gold.fact_claims
    WHERE line_of_business = 'motor'
    GROUP BY ALL
)
SELECT f.policy_id, f.vehicle_id, f.year,
       f.earned_exposure AS exposure,
       f.driver_age_at_start AS driver_age,
       CAST(f.sum_insured AS DOUBLE) AS sum_insured,
       c.region, v.usage,
       CAST(coalesce(n.claims, 0) AS INTEGER) AS claims
FROM gold.fact_premiums f
JOIN gold.dim_customer c USING (customer_id)
JOIN gold.dim_vehicle v ON v.vehicle_id = f.vehicle_id
LEFT JOIN counted n
       ON n.policy_id = f.policy_id AND n.vehicle_id = f.vehicle_id AND n.year = f.year
WHERE f.line_of_business = 'motor'
  AND f.year BETWEEN 2024 AND 2026
  AND f.earned_exposure > 0
"""


def add_bands(df: pd.DataFrame) -> pd.DataFrame:
    """Group age and vehicle value into bands, so each band gets its own risk level."""
    return df.assign(
        age_band=pd.cut(df["driver_age"], AGE_BANDS, right=False).astype(str),
        value_band=pd.cut(df["sum_insured"], VALUE_BANDS, right=False).astype(str),
    )


def add_risk_group(df: pd.DataFrame) -> pd.DataFrame:
    """Mark (1 or 0) young drivers with expensive cars in the three risk regions."""
    young = df["driver_age"] < RISK_AGE
    expensive = df["sum_insured"] >= RISK_VALUE
    return df.assign(
        risk_group=(young & expensive & df["region"].isin(RISK_REGIONS)).astype(int)
    )


def load_table() -> pd.DataFrame:
    return add_risk_group(add_bands(run(TABLE_SQL)))


def fit_glm(train: pd.DataFrame, formula: str = FORMULA):
    """Poisson GLM: the standard insurance model for counting claims.

    The offset tells the model that a car insured for half a year
    had only half the chance to claim.
    """
    return smf.glm(
        formula,
        data=train,
        family=sm.families.Poisson(),
        offset=np.log(train["exposure"]),
    ).fit()


def predict(model, df: pd.DataFrame) -> pd.Series:
    """Expected number of claims for each row."""
    return model.predict(df, offset=np.log(df["exposure"]))


def poisson_deviance(actual, expected) -> float:
    """Average prediction error for counts. Lower is better."""
    actual, expected = np.asarray(actual, float), np.asarray(expected, float)
    log_part = np.where(
        actual > 0, actual * np.log(np.where(actual > 0, actual, 1) / expected), 0
    )
    return float(2 * np.mean(log_part - (actual - expected)))


def actual_vs_expected(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Compare real and predicted claims per group. A ratio of 1.0 is a perfect match."""
    out = df.groupby(by, as_index=False)[["exposure", "claims", "expected"]].sum()
    return out.assign(ratio=out["claims"] / out["expected"])


def main() -> None:
    table = load_table()
    train = table[table["year"] < TEST_YEAR]
    test = table[table["year"] == TEST_YEAR]
    print(f"{len(table):,} rows, {table['claims'].sum():,} claims")

    model = fit_glm(train)
    test = test.assign(expected=predict(model, test))

    average = train["claims"].sum() / train["exposure"].sum()
    baseline = poisson_deviance(test["claims"], average * test["exposure"])
    glm = poisson_deviance(test["claims"], test["expected"])
    print(f"\nError on {TEST_YEAR} (lower is better)")
    print(f"  Same rate for everyone: {baseline:.4f}")
    print(f"  GLM:                    {glm:.4f}")

    print("\nActual vs expected claims by age")
    print(actual_vs_expected(test, ["age_band"]).round(2).to_string(index=False))

    groups = actual_vs_expected(test, ["age_band", "value_band", "region"])
    worst = groups[groups["exposure"] >= 30].nlargest(10, "ratio")
    print("\nGroups the GLM underestimates most (at least 30 vehicle-years)")
    print(worst.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
