"""Find the most profitable price for every car, within limits the user sets.

The user gives a goal: how many customers to keep, the largest increase allowed, and
whether good customers may pay more. The computer chooses the prices.

How it works. Raising a price earns more from those who stay, but some leave. For one
car there is a price where the two balance, and a formula gives it. To keep enough
customers, we pretend each one is worth a bonus, and raise that bonus until enough stay.
Customers whose increase earns the least for each one who leaves are then left alone.

Run with:  uv run python -m coral_bay.risk.optimise
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from coral_bay.risk.portfolio import Assumptions
from coral_bay.risk.scenarios import Market, Plan, load_cars, outcome
from coral_bay.risk.severity import fit_models, load_claims, load_vehicles

KINDS = ["Risk group", "Others expected to lose money", "Good customers"]
SMALLEST = 0.01  # an increase below 1% is not worth a letter


@dataclass(frozen=True)
class Goal:
    """What the user wants. The computer does the rest."""

    keep: float = 0.97  # keep at least this share of customers
    largest: float = np.inf  # no increase above this, for anyone
    good: float = 0.0  # customers expected to make a profit may pay up to this more


def highest_increase(cars: pd.DataFrame, goal: Goal) -> np.ndarray:
    """The most each car's price may rise.

    Loss-making cars may go up to their fair price. That is never more than the price
    that covers their own claims, our expenses and the target profit.
    """
    fair = (cars["walk_away_price"] / cars["premium"] - 1).to_numpy()
    losing = (cars["expected_profit"] < 0).to_numpy()
    allowed = np.where(losing, np.maximum(fair, goal.good), goal.good)
    return np.clip(allowed, 0, goal.largest)


def _best_increase(
    cars: pd.DataFrame,
    highest: np.ndarray,
    bonus: float,
    market: Market,
    assume: Assumptions,
) -> np.ndarray:
    """The best increase for each car, if keeping a customer for a year earns a bonus."""
    kept = 1 - assume.expenses * (1 - market.fixed_share)  # of each dollar of premium
    income = kept * cars["premium"].to_numpy()
    cost = cars["expected"].to_numpy() * (1 + market.claims_shock)
    extra = bonus * cars["exposure"].to_numpy()

    def worth(change: np.ndarray, cost: np.ndarray) -> np.ndarray:
        return market.accepted(change) * (income * (1 + change) - cost + extra)

    raised_cost = cost * (1 + market.adverse)
    if 0 < market.accept_10 < 1:
        # Where the slope of worth() is zero. It rises before this point and falls after
        leaving = -np.log(market.accept_10) / 0.10
        change = 1 / leaving - 1 + (raised_cost - extra) / income
        change = np.minimum(np.maximum(change, SMALLEST), highest)
    else:
        change = highest
    better = worth(change, raised_cost) > worth(np.zeros(len(cars)), cost)
    return np.where(better & (change >= SMALLEST), change, 0.0)


def best_prices(
    cars: pd.DataFrame, goal: Goal, market: Market, assume: Assumptions
) -> Plan:
    """The most profitable increases that keep enough customers."""
    highest = highest_increase(cars, goal)
    exposure = cars["exposure"].to_numpy()

    def solve(bonus: float) -> np.ndarray:
        return _best_increase(cars, highest, bonus, market, assume)

    def enough(change: np.ndarray) -> bool:
        kept = (market.accepted(change) * exposure).sum()
        return bool(kept >= goal.keep * exposure.sum() - 1e-9)

    change = solve(0.0)
    if len(cars) and not enough(change):
        low, high = 0.0, 1000.0
        while not enough(solve(high)) and high < 1e12:
            low, high = high, 2 * high
        for _ in range(40):
            middle = (low + high) / 2
            low, high = (low, middle) if enough(solve(middle)) else (middle, high)
        change = solve(high)
        if not enough(change):  # only possible if a price rise makes everyone leave
            change = np.zeros(len(cars))
    return Plan(change, np.zeros(len(cars), bool))


def trade_off(
    cars: pd.DataFrame,
    goal: Goal,
    market: Market,
    worse: Market,
    assume: Assumptions,
    shares: Sequence[float],
) -> pd.DataFrame:
    """The best plan for each share of customers to keep.

    "worse" shows the same plans if customers turn out to react more strongly.
    """
    rows = []
    for keep in shares:
        plan = best_prices(cars, Goal(keep, goal.largest, goal.good), market, assume)
        expected, bad = (outcome(cars, plan, m, assume) for m in (market, worse))
        rows.append(
            {
                "keep": keep,
                "kept": expected["customers_kept"],
                "profit": expected["profit"],
                "profit_if_worse": bad["profit"],
                "kept_if_worse": bad["customers_kept"],
            }
        )
    return pd.DataFrame(rows)


def who_pays_more(
    cars: pd.DataFrame, plan: Plan, market: Market, assume: Assumptions
) -> pd.DataFrame:
    """The plan in a few plain groups: who gets an increase, and who is left alone.

    Shows claims for every TT$100 of price, both expected by the models and actual.
    """
    raised = plan.change > 0
    kind = np.select(
        [cars["risk_group"] == 1, cars["expected_profit"] < 0],
        ["Risk group", "Others expected to lose money"],
        "Good customers",
    )
    df = cars.assign(
        who=pd.Categorical(kind, KINDS, ordered=True),
        raised=raised,
        new=cars["premium"] * (1 + plan.change),
        stay=cars["exposure"] * market.accepted(plan.change),
    )
    total = df.groupby(["who", "raised"], observed=True)[
        ["exposure", "premium", "new", "expected", "incurred", "stay"]
    ].sum()
    out = pd.DataFrame(
        {
            "cars": total["exposure"],
            "price_now": total["premium"] / total["exposure"],
            "new_price": total["new"] / total["exposure"],
            "change": total["new"] / total["premium"] - 1,
            "stay": total["stay"] / total["exposure"],
            "expected_claims": 100 * total["expected"] / total["premium"],
            "actual_claims": 100 * total["incurred"] / total["premium"],
        }
    )
    return out.reset_index().sort_values(["raised", "who"], ascending=[False, True])


def main() -> None:
    vehicles, assume, market = load_vehicles(), Assumptions(), Market()
    cars = load_cars(fit_models(load_claims(), vehicles), vehicles, assume)
    for goal in (Goal(), Goal(good=0.10), Goal(0.95, good=0.10), Goal(0.9, good=0.10)):
        plan = best_prices(cars, goal, market, assume)
        result = outcome(cars, plan, market, assume)
        print(
            f"\nKeep {goal.keep:.0%}, good customers up to +{goal.good:.0%}: profit "
            f"TT${result['profit'] / 1e6:.1f}m, keeps {result['customers_kept']:.1%}, "
            f"raises {(plan.change > 0).mean():.0%} of cars"
        )
        print(who_pays_more(cars, plan, market, assume).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
