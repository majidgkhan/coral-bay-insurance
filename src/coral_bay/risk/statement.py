"""A motor underwriting statement: actual years, and what a plan is expected to do.

It stops at the underwriting result. Reinsurance, investment income and tax are not in
the data, so they are left out.
"""

from dataclasses import replace

import numpy as np
import pandas as pd

from coral_bay.risk.portfolio import Assumptions
from coral_bay.risk.scenarios import Market, Plan, outcome


def lines(
    cars: float,
    premium: float,
    claims: float,
    fixed: float,
    variable: float,
    winning: float = 0.0,
) -> dict[str, float]:
    """The statement, from top to bottom. Costs are negative."""
    result = premium - claims - fixed - variable - winning
    ratio = (lambda x: x / premium) if premium else (lambda x: np.nan)
    return {
        "Earned premium": premium,
        "Claims incurred": -claims,
        "Margin after claims": premium - claims,
        "Variable expenses": -variable,
        "Fixed expenses": -fixed,
        "Cost of winning customers": -winning,
        "Underwriting result": result,
        "Loss ratio": ratio(claims),
        "Expense ratio": ratio(fixed + variable + winning),
        "Combined ratio": ratio(claims + fixed + variable + winning),
        "Cars insured": cars,
        "Average premium per car": premium / cars if cars else np.nan,
        "Average claims cost per car": claims / cars if cars else np.nan,
    }


def actual(
    vehicles: pd.DataFrame, year: int, market: Market, assume: Assumptions
) -> dict[str, float]:
    """What really happened in one year, with expenses assumed."""
    rows = vehicles[vehicles["year"] == year]
    premium = rows["premium"].sum()
    expenses = assume.expenses * premium
    fixed = expenses * market.fixed_share
    return lines(
        rows["exposure"].sum(), premium, rows["incurred"].sum(), fixed, expenses - fixed
    )


def expected(
    cars: pd.DataFrame, plan: Plan, market: Market, assume: Assumptions
) -> dict[str, float]:
    """What the models expect under a plan. Fixed expenses stay at today's level."""
    result = outcome(cars, plan, market, assume)
    fixed = assume.expenses * market.fixed_share * cars["premium"].sum()
    variable = assume.expenses * (1 - market.fixed_share) * result["premium"]
    kept = result["customers_kept"] * cars["exposure"].sum()
    return lines(
        kept + result["new_cars"],
        result["premium"],
        result["claims"],
        fixed,
        variable,
        result["win_cost"],
    )


def bridge(
    cars: pd.DataFrame, plan: Plan, market: Market, assume: Assumptions
) -> pd.DataFrame:
    """The steps from today's expected profit to the plan's. They add up exactly."""
    nothing = Plan(np.zeros(len(cars)), np.zeros(len(cars), bool))
    no_growth = replace(plan, growth=None)
    before, after = (expected(cars, p, market, assume) for p in (nothing, no_growth))
    today = cars["premium"].to_numpy()
    stay = np.where(plan.removed, 0.0, market.accepted(plan.change))
    start = before["Underwriting result"]
    end = expected(cars, plan, market, assume)["Underwriting result"]
    costs = ["Variable expenses", "Fixed expenses"]
    steps = [
        ("Do nothing", start),
        ("Premium lost from leavers", -((1 - stay) * today).sum()),
        ("Higher prices", (stay * today * plan.change).sum()),
        ("Lower claims", after["Claims incurred"] - before["Claims incurred"]),
        ("Lower expenses", sum(after[c] - before[c] for c in costs)),
    ]
    if plan.new_share.any():
        steps.append(("New customers", end - after["Underwriting result"]))
    steps.append(("Your plan", end))
    out = pd.DataFrame(steps, columns=["step", "amount"])
    # A total starts at zero; every other bar starts where the one before it ended
    level = out["amount"][:-1].cumsum()
    first = [0.0, *level[:-1], 0.0]
    last = [*level, end]
    return out.assign(low=np.minimum(first, last), high=np.maximum(first, last))
