"""Find the most profitable price for every car, within limits the user sets.

The user gives a goal: how many customers to keep, the largest increase allowed, and
whether good customers may pay more. The computer chooses the prices.

How it works. Raising a price earns more from those who stay, but some leave. For one
car there is a price where the two balance, and a formula gives it. To keep enough
customers, we pretend each one is worth a bonus, and raise that bonus until enough stay.
Customers whose increase earns the least for each one who leaves are then left alone.
This is non-linear programming, solved with a Lagrange multiplier (the bonus).

The other methods imagine many years first, then use linear programming: the safest in bad
years (CVaR), a balance (the efficient frontier), robust, and a chance limit.

Run with:  uv run python -m coral_bay.risk.optimise
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from coral_bay.risk.portfolio import Assumptions
from coral_bay.risk.scenarios import (
    Doubt,
    Market,
    Plan,
    claim_years,
    load_cars,
    outcome,
)
from coral_bay.risk.severity import Models, fit_models, load_claims, load_vehicles

KINDS = ["Risk group", "Others expected to lose money", "Good customers"]
WORST = 0.05  # the worst years: 1 in 20
STEPS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])  # of the highest increase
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
    other: np.ndarray | float = 0.0,
) -> np.ndarray:
    """The best increase for each car, if keeping a customer for a year earns a bonus."""
    kept = 1 - assume.expenses * (1 - market.fixed_share)  # of each dollar of premium
    income = kept * cars["premium"].to_numpy()
    cost = cars["expected"].to_numpy() * (1 + market.claims_shock)
    extra = (bonus + other) * cars["exposure"].to_numpy()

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
    cars: pd.DataFrame,
    goal: Goal,
    market: Market,
    assume: Assumptions,
    other: np.ndarray | float = 0.0,
) -> Plan:
    """The most profitable increases that keep enough customers.

    other is what a car's owner earns us in a year besides motor: we lose it if they leave.
    """
    highest = highest_increase(cars, goal)
    exposure = cars["exposure"].to_numpy()

    def solve(bonus: float) -> np.ndarray:
        return _best_increase(cars, highest, bonus, market, assume, other)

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


def bad_year_average(profits: np.ndarray, share: float = WORST) -> float:
    """The average profit in the worst years. Known as CVaR, or expected shortfall."""
    worst = max(round(share * len(profits)), 1)
    return float(np.sort(profits)[:worst].mean())


@dataclass(frozen=True)
class Choices:
    """Groups of similar cars, the choices for each, and what every choice earns.

    A choice is how far to go towards the highest increase, or, last, to let them go.
    """

    group: np.ndarray  # the group of each car
    highest: np.ndarray  # the largest increase each car may get
    may_go: np.ndarray  # groups that lose money, so may be let go
    profit: np.ndarray  # one row for each imagined year, one column for each choice
    worst_cases: np.ndarray  # the same, but one row for each way our guesses may fail
    kept: np.ndarray  # share of all customers who stay, for each choice
    ratio: np.ndarray  # expected claims for each dollar of price, for each car


def list_choices(
    cars: pd.DataFrame,
    goal: Goal,
    models: Models,
    market: Market,
    assume: Assumptions,
    years: int = 600,
    seed: int = 101,
) -> Choices:
    """Imagine many years, and work out what each choice would earn in each of them.

    The seed differs from the one used to judge plans, so no plan is tested on the
    years it was built from.
    """
    highest = highest_increase(cars, goal)
    losing = (cars["expected_profit"] < 0).to_numpy()
    can = (highest >= SMALLEST) | losing
    ratio = (cars["expected"] / cars["premium"]).to_numpy()
    band = np.digitize(ratio, [0.45, 0.55, 0.65, 0.75, 0.85, 1.0, 1.3, 1.7])
    in_group = cars["risk_group"].to_numpy() == 1
    key = np.where(can, 1 + band + 10 * in_group + 20 * losing, 0)
    groups, group = np.unique(key, return_inverse=True)
    changes = [np.where(highest * s >= SMALLEST, highest * s, 0.0) for s in STEPS]

    n, k = len(groups), len(STEPS) + 1
    premium, size = cars["premium"].to_numpy(), cars["exposure"].to_numpy()
    income = premium * (1 - assume.expenses * (1 - market.fixed_share))
    profit, kept = np.zeros((years, n * k)), np.zeros(n * k)
    draw = claim_years(cars, models, market, Doubt(), years, seed)
    for year, (cost, mood, real) in enumerate(draw):
        for j, change in enumerate(changes):
            stays = mood < real.accepted(change)
            extra = np.where(change > 0, 1 + real.adverse, 1.0)
            made = stays * (income * (1 + change) - cost * extra)
            profit[year, j::k] = np.bincount(group, made, n)

    doubt = Doubt()
    worst_cases = []
    for accept, adverse, claims, risky in product(
        (-doubt.accept, 0.0, doubt.accept),
        (0.0, doubt.adverse),
        (1 - doubt.claims, 1 + doubt.claims),
        (1 - doubt.risk_group, 1 + doubt.risk_group),
    ):
        real = replace(
            market, accept_10=float(np.clip(market.accept_10 + accept, 0, 1))
        )
        cost = cars["expected"].to_numpy() * (1 + market.claims_shock) * claims
        cost = cost * np.where(in_group, risky, 1.0)
        row = np.zeros(n * k)
        for j, change in enumerate(changes):
            extra = np.where(change > 0, 1 + market.adverse + adverse, 1.0)
            made = real.accepted(change) * (income * (1 + change) - cost * extra)
            row[j::k] = np.bincount(group, made, n)
        worst_cases.append(row)
    for j, change in enumerate(changes):
        kept[j::k] = np.bincount(group, size * market.accepted(change), n) / size.sum()
    return Choices(
        group,
        highest,
        np.bincount(group, losing, n) > 0,
        profit,
        np.array(worst_cases),
        kept,
        ratio,
    )


def _best_mix(
    choices: Choices, keep: float, average: np.ndarray, floor: np.ndarray, tail: float
) -> np.ndarray:
    """The best mix of choices for each group: a linear program.

    It maximises average @ mix, plus the average of the worst share (tail) of the rows of
    floor. When tail covers a single row, that is the worst row itself.
    """
    rows, size = floor.shape
    n = len(choices.may_go)
    k = size // n
    unit = max(np.abs(floor).max(), np.abs(average).max(), 1e-9)
    # Unknowns: the mix, a threshold, and how far each row falls below it
    cost = np.concatenate(
        [-average / unit, [-1.0], np.full(rows, 1 / max(tail * rows, 1.0))]
    )
    below = np.hstack([-floor / unit, np.ones((rows, 1)), -np.eye(rows)])
    enough = np.concatenate([-choices.kept, np.zeros(rows + 1)])
    whole = np.hstack([np.kron(np.eye(n), np.ones(k)), np.zeros((n, rows + 1))])
    limits = [
        (0, 1 if j < k - 1 or choices.may_go[g] else 0)
        for g in range(n)
        for j in range(k)
    ]
    found = linprog(
        cost,
        A_ub=np.vstack([below, enough]),
        b_ub=np.concatenate([np.zeros(rows), [-keep + 1e-9]]),
        A_eq=whole,
        b_eq=np.ones(n),
        bounds=limits + [(None, None)] + [(0, None)] * rows,
        method="highs",
    )
    if not found.success:
        raise RuntimeError(f"No plan found: {found.message}")
    return np.clip(found.x[:size], 0, 1)


def balanced_mix(choices: Choices, keep: float, safety: float) -> np.ndarray:
    """A point on the efficient frontier: 0 is the best average, 1 the best bad years."""
    average = (1 - safety) * choices.profit.mean(axis=0)
    return _best_mix(choices, keep, average, safety * choices.profit, WORST)


def robust_mix(choices: Choices, keep: float) -> np.ndarray:
    """The best result if our guesses turn out wrong in the worst way."""
    nothing = np.zeros(choices.worst_cases.shape[1])
    return _best_mix(choices, keep, nothing, choices.worst_cases, 0.0)


def chance_mix(choices: Choices, keep: float, chance: float) -> tuple[np.ndarray, bool]:
    """The best average with at least this chance of a profit, and if that was possible.

    It picks from the frontier, so a slightly better plan could exist outside it. If no
    plan is good enough, it returns the one with the best chance.
    """
    found = []
    for safety in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
        mix = balanced_mix(choices, keep, safety)
        years = choices.profit @ mix
        found.append((years.mean(), (years > 0).mean(), mix))
    good = [f for f in found if f[1] >= chance]
    if good:
        return max(good, key=lambda f: f[0])[2], True
    return max(found, key=lambda f: (f[1], f[0]))[2], False


def mix_to_plan(
    cars: pd.DataFrame, choices: Choices, mix: np.ndarray, goal: Goal, market: Market
) -> Plan:
    """One decision for each car. In a group that is partly let go, the dearest go."""
    size, group = cars["exposure"].to_numpy(), choices.group
    mix = mix.reshape(len(choices.may_go), -1)
    go, stay = mix[:, -1], mix[:, :-1]
    share = stay @ STEPS / np.maximum(stay.sum(axis=1), 1e-9)
    order = np.lexsort((-choices.ratio, group))
    ranked = pd.Series(size[order]).groupby(group[order])
    so_far = np.empty(len(cars))
    so_far[order] = ranked.cumsum() / ranked.transform("sum")
    removed = so_far <= go[group] + 1e-9
    change = np.where(removed, 0.0, choices.highest * share[group])

    def shrink(by: float) -> np.ndarray:
        return np.where(change * by >= SMALLEST, change * by, 0.0)

    def enough_stay(by: float) -> bool:
        staying = np.where(removed, 0.0, market.accepted(shrink(by)))
        return (staying * size).sum() >= goal.keep * size.sum() - 1e-9

    # Giving a whole group its average increase can lose slightly more customers
    low, high = 0.0, 1.0
    if not enough_stay(high):
        for _ in range(30):
            middle = (low + high) / 2
            low, high = (middle, high) if enough_stay(middle) else (low, middle)
        high = low
    return Plan(shrink(high), removed)


def safest_prices(
    cars: pd.DataFrame,
    goal: Goal,
    models: Models,
    market: Market,
    assume: Assumptions,
    years: int = 600,
) -> Plan:
    """The plan that does best in the worst years (tail risk management, CVaR)."""
    choices = list_choices(cars, goal, models, market, assume, years)
    return mix_to_plan(
        cars, choices, balanced_mix(choices, goal.keep, 1.0), goal, market
    )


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
        removed=plan.removed,
        new=cars["premium"] * (1 + plan.change),
        stay=cars["exposure"]
        * np.where(plan.removed, 0.0, market.accepted(plan.change)),
    )
    total = df.groupby(["who", "raised", "removed"], observed=True)[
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
    return out.reset_index().sort_values(
        ["removed", "raised", "who"], ascending=[False, False, True]
    )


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
