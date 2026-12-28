"""Model health check: are the claims models still working in the latest year?

Each check gives OK, Watch or Act. A gap must be too big to be luck before it counts,
otherwise the check would raise an alarm most years for no reason.

Run with:  uv run python -m coral_bay.risk.health
It ends with an error code if any check says Act, so it can run on a schedule.
"""

import numpy as np
import pandas as pd

from coral_bay.risk.frequency import TEST_YEAR, poisson_deviance, predict
from coral_bay.risk.severity import (
    expected_cost,
    fit_models,
    load_claims,
    load_vehicles,
)

OK, WATCH, ACT = "OK", "Watch", "Act"

# Our own choices, not rules from the data. Management should agree them.
WATCH_GAP, ACT_GAP = 0.05, 0.10  # actual against expected
WATCH_MIX, ACT_MIX = 0.10, 0.25  # stability index: the usual industry limits
WATCH_GROWTH = 1.5  # the risk group's share of cars, against the years learned from
WATCH_OPEN = 0.10  # share of claims not settled yet
# How many standard errors a gap must be before we believe it. Watch is an early warning, so
# it needs less proof. Act needs more, because one of five comparisons can look odd by luck.
WATCH_PROOF, ACT_PROOF = 2.0, 2.6

MIX = {
    "age_band": "driver age",
    "value_band": "car value",
    "region": "region",
    "usage": "vehicle use",
}


def judge(actual: float, expected: float, luck: float) -> str:
    """Compare a total with what we expected. luck is its standard error."""
    gap, proof = abs(actual / expected - 1), abs(actual - expected) / luck
    if gap >= ACT_GAP and proof >= ACT_PROOF:
        return ACT
    return WATCH if gap >= WATCH_GAP and proof >= WATCH_PROOF else OK


def stability(before: pd.Series, now: pd.Series) -> float:
    """How much the mix of customers has changed (the population stability index).

    0 means no change. Both inputs are exposure by group.
    """
    both = pd.concat([before, now], axis=1).fillna(0)
    shares = (both / both.sum()).clip(lower=1e-4)
    old, new = shares.iloc[:, 0], shares.iloc[:, 1]
    return float(((new - old) * np.log(new / old)).sum())


def health_check(claims: pd.DataFrame, vehicles: pd.DataFrame) -> pd.DataFrame:
    """Every check, with its result, status and meaning in plain English."""
    models = fit_models(claims, vehicles)
    past = vehicles[vehicles["year"] < TEST_YEAR]
    now = vehicles[vehicles["year"] == TEST_YEAR]
    now = now.assign(
        count=predict(models.frequency, now), cost=expected_cost(now, *models)
    )
    found = []

    def add(check: str, result: str, status: str, meaning: str) -> None:
        found.append(
            {"check": check, "result": result, "status": status, "meaning": meaning}
        )

    def compare(check, rows, actual, expected, meaning) -> None:
        real, due = rows[actual].sum(), rows[expected].sum()
        if actual == "claims":
            luck = np.sqrt(due)
        else:
            luck = np.sqrt(((rows[actual] - rows[expected]) ** 2).sum())
        # The model learned from a limited past, so what we expect is uncertain too
        same = past[past["risk_group"].isin(rows["risk_group"].unique())]
        luck *= np.sqrt(1 + rows["exposure"].sum() / same["exposure"].sum())
        result = f"{100 * real / due:.1f} for every 100 expected"
        add(check, result, judge(real, due, luck), meaning)

    group, rest = now[now["risk_group"] == 1], now[now["risk_group"] == 0]
    compare(
        "Number of claims", now, "claims", "count", "Do we expect the right number?"
    )
    compare("Cost of claims", now, "incurred", "cost", "Do we expect the right cost?")
    if len(group):
        compare(
            "Risk group: number of claims",
            group,
            "claims",
            "count",
            "Are we still right about the riskiest customers?",
        )
        compare(
            "Risk group: cost of claims",
            group,
            "incurred",
            "cost",
            "Would the new prices cover their claims?",
        )
    compare(
        "Everyone else: cost of claims",
        rest,
        "incurred",
        "cost",
        "Are ordinary customers becoming dearer?",
    )

    flat = now["exposure"] * past["claims"].sum() / past["exposure"].sum()
    better = 1 - poisson_deviance(now["claims"], now["count"]) / poisson_deviance(
        now["claims"], flat
    )
    add(
        "Better than one price for all",
        f"{100 * better:.1f}% less error",
        OK if better > 0 else ACT,
        "Does the model beat charging everyone the average?",
    )

    for column, name in MIX.items():
        moved = stability(
            past.groupby(column)["exposure"].sum(),
            now.groupby(column)["exposure"].sum(),
        )
        add(
            f"Customer mix: {name}",
            f"{moved:.3f} (0 is no change)",
            ACT if moved >= ACT_MIX else WATCH if moved >= WATCH_MIX else OK,
            "Are these the kind of customers the model learned from?",
        )

    def share(rows: pd.DataFrame) -> float:
        in_group = rows.loc[rows["risk_group"] == 1, "exposure"].sum()
        return 100 * in_group / rows["exposure"].sum()

    add(
        "Customer mix: risk group",
        f"{share(now):.1f}% of cars, was {share(past):.1f}%",
        WATCH if share(now) > WATCH_GROWTH * share(past) else OK,
        "Is the loss-making group growing?",
    )
    still_open = (claims.loc[claims["year"] == TEST_YEAR, "status"] == "open").mean()
    add(
        "Claims still open",
        f"{100 * still_open:.0f}%",
        WATCH if still_open > WATCH_OPEN else OK,
        "Are the latest costs final? Open claims are estimates.",
    )
    return pd.DataFrame(found)


def overall(checks: pd.DataFrame) -> str:
    """The worst status of all the checks."""
    return next(s for s in (ACT, WATCH, OK) if (checks["status"] == s).any())


def main() -> None:
    checks = health_check(load_claims(), load_vehicles())
    print(f"Claims models in {TEST_YEAR}: {overall(checks)}\n")
    print(checks[["status", "check", "result"]].to_string(index=False))
    raise SystemExit(overall(checks) == ACT)


if __name__ == "__main__":
    main()
