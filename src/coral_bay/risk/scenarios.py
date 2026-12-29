"""What happens to motor profit if we remove, reprice or cap? Scenarios, not forecasts.

The data has no price increases in it, so nobody can know who would accept one.
Acceptance is therefore an assumption (see Market) that the user should vary.

Run with:  uv run python -m coral_bay.risk.scenarios
"""

from collections.abc import Callable, Collection
from dataclasses import dataclass, replace
from itertools import product

import numpy as np
import pandas as pd

from coral_bay.app.queries import run
from coral_bay.risk.frequency import (
    TEST_YEAR,
    add_bands,
    add_risk_group,
    predict,
)
from coral_bay.risk.portfolio import Assumptions, add_prices
from coral_bay.risk.severity import Models, fit_models, load_claims, load_vehicles

UNDO_CUT = 1 / 0.9 - 1  # renewals in 2025 were cut by 10%; this puts it back

# For each active motor policy: the other kinds of active policy the same customer holds
OTHER_POLICIES_SQL = """
SELECT m.policy_id, string_agg(DISTINCT o.line_of_business, ', '
                               ORDER BY o.line_of_business) AS other_policies
FROM gold.dim_policy m
JOIN gold.dim_policy o ON o.customer_id = m.customer_id
WHERE m.line_of_business = 'motor' AND m.status = 'active'
  AND o.line_of_business <> 'motor' AND o.status = 'active'
GROUP BY m.policy_id
"""


@dataclass(frozen=True)
class Market:
    """How customers and costs behave. All of these are assumptions."""

    accept_10: float = 0.90  # share who accept a 10% increase; bigger ones lose more
    adverse: float = 0.0  # extra claims cost of those who accept an increase
    claims_shock: float = 0.0  # all claims cost this much more than expected
    fixed_share: float = 0.0  # share of expenses that stay when customers leave
    win_cost: float = 0.15  # one-off cost of winning a customer, share of their premium
    new_claims: float = 0.10  # extra claims cost of new customers

    def accepted(self, change: np.ndarray) -> np.ndarray:
        """Share who stay. Two 10% increases lose as many as one 20% increase."""
        steps = np.maximum(change, 0) / 0.10
        return np.where(steps > 0, self.accept_10**steps, 1.0)


@dataclass(frozen=True)
class Doubt:
    """How wrong our own estimates could be. These sizes are assumptions too."""

    accept: float = 0.20  # the share who accept a 10% increase: this much either way
    claims: float = 0.10  # error in all expected claims costs (one std. dev.)
    risk_group: float = 0.10  # further error for the risk group (one std. dev.)
    adverse: float = 0.20  # extra cost of those who accept: anything from 0 to this
    new_claims: float = 0.10  # extra cost of new customers: this much either way


@dataclass(frozen=True)
class Plan:
    """A price change for every car, which cars are not renewed, and any growth.

    growth is how many new customers like this one we win: 0.1 means one for every ten.
    They pay the plan's price.
    """

    change: np.ndarray
    removed: np.ndarray
    growth: np.ndarray | None = None

    @property
    def new_share(self) -> np.ndarray:
        return np.zeros(len(self.change)) if self.growth is None else self.growth


def make_plan(
    cars: pd.DataFrame,
    everyone: float = 0.0,
    cap: float = np.inf,
    phase: float = 1.0,
    risk_group_only: bool = False,
) -> Plan:
    """Raise everyone by a little, and loss-making cars towards the walk-away price.

    Only cars expected to lose money get the bigger increase, so losing one of them
    does not cost anything. phase is the part of the increase applied so far.
    """
    needed = (cars["walk_away_price"] / cars["premium"] - 1).to_numpy()
    fix = np.where(chosen(cars, risk_group_only), np.minimum(needed, cap), 0.0)
    return Plan(np.maximum(fix, everyone) * phase, np.zeros(len(cars), bool))


def cluster_plan(
    cars: pd.DataFrame,
    names: pd.Series,
    walk_away: Collection[str] = (),
    stop: Collection[str] = (),
    rise: Collection[str] = (),
    rise_by: float = 0.0,
    everyone: float = 0.0,
    cap: float = np.inf,
    grow: Collection[str] = (),
    grow_by: float = 0.0,
) -> Plan:
    """A plan made by choosing clusters. If a car gets several increases, the largest wins.

    In a walk-away cluster only the cars expected to lose money are repriced. A cluster
    that is stopped does not grow.
    """
    fix = make_plan(cars, everyone, cap).change
    fix = np.where(names.isin(list(walk_away)), fix, everyone)
    change = np.maximum(fix, np.where(names.isin(list(rise)), rise_by, 0.0))
    removed = names.isin(list(stop)).to_numpy()
    growth = np.where(names.isin(list(grow)) & ~removed, grow_by, 0.0)
    return Plan(np.where(removed, 0.0, change), removed, growth)


def chosen(cars: pd.DataFrame, risk_group_only: bool = False) -> np.ndarray:
    """Cars expected to lose money, or only those of them in the risk group."""
    losing = (cars["expected_profit"] < 0).to_numpy()
    return losing & (cars["risk_group"] == 1).to_numpy() if risk_group_only else losing


def is_protected(
    cars: pd.DataFrame, plan: Plan, market: Market, assume: Assumptions
) -> bool:
    """True if we can afford to lose everyone the plan touches, and win nobody new.

    No profitable car may be touched, and profit must hold up even if they all leave.
    Checking profit alone is not enough: losing every customer "beats" a loss too.
    """
    touched = (plan.change > 0) | plan.removed
    if (touched & ~chosen(cars)).any():
        return False
    nobody = replace(market, accept_10=0.0)
    nothing = Plan(np.zeros(len(cars)), np.zeros(len(cars), bool))
    if outcome(cars, plan, market, assume)["new_profit"] < 0:
        return False
    worst = outcome(cars, replace(plan, growth=None), nobody, assume)["profit"]
    return bool(worst >= outcome(cars, nothing, market, assume)["profit"])


def standard_plans(cars: pd.DataFrame) -> dict[str, Plan]:
    none = np.zeros(len(cars))
    return {
        "Do nothing": Plan(none, np.zeros(len(cars), bool)),
        "Remove risk group": Plan(none, chosen(cars, risk_group_only=True)),
        "Remove loss-making cars": Plan(none, chosen(cars)),
        "Walk-away price: risk group": make_plan(cars, risk_group_only=True),
        "Walk-away price: all loss-making": make_plan(cars),
        "Walk-away price, phased: year 1": make_plan(cars, phase=0.5),
        "Increase capped at 25%": make_plan(cars, cap=0.25),
        "Undo the 10% cut for all": make_plan(cars, everyone=UNDO_CUT, cap=0.0),
        "Undo the cut + walk-away price": make_plan(cars, everyone=UNDO_CUT),
    }


def next_year(
    vehicles: pd.DataFrame, models: Models, assume: Assumptions
) -> pd.DataFrame:
    """Every car on an active policy, priced for its next full year, a year older."""
    now = vehicles[(vehicles["year"] == TEST_YEAR) & (vehicles["status"] == "active")]
    nxt = now.assign(
        driver_age=now["driver_age"] + 1,
        premium=now["premium"] / now["exposure"],
        exposure=1.0,
    )
    return add_prices(add_risk_group(add_bands(nxt)), models, assume)


def renewal_list(
    vehicles: pd.DataFrame,
    models: Models,
    assume: Assumptions,
    planner: Callable[[pd.DataFrame], Plan] = make_plan,
) -> pd.DataFrame:
    """The action list: every car on an active policy that the plan would change.

    Each car is priced for its next full year, when the driver is a year older.
    """
    cars = next_year(vehicles, models, assume)
    plan = planner(cars)
    change, removed = plan.change, plan.removed
    out = pd.DataFrame(
        {
            "action": np.where(removed, "Do not renew", "New price"),
            "policy_id": cars["policy_id"],
            "vehicle_id": cars["vehicle_id"],
            "region": cars["region"],
            "age_at_renewal": cars["driver_age"],
            "car_value": cars["sum_insured"],
            "risk_group": np.where(cars["risk_group"] == 1, "yes", "no"),
            "price_now": cars["premium"].round(2),
            "expected_claims_cost": cars["expected"].round(2),
            "new_price": (cars["premium"] * (1 + change)).round(2).mask(removed),
            "change_percent": pd.Series(100 * change, cars.index)
            .round(1)
            .mask(removed),
        }
    )
    return out[(change > 0) | removed].sort_values(
        "change_percent", ascending=False, na_position="first"
    )


def add_other_policies(actions: pd.DataFrame) -> pd.DataFrame:
    """Add what else each customer holds, so staff know who to call before writing."""
    other = run(OTHER_POLICIES_SQL).set_index("policy_id")["other_policies"]
    return actions.assign(
        other_policies=actions["policy_id"].map(other).astype("str").fillna("none")
    )


def profit_of(
    premium: float,
    claims: float,
    today: float,
    market: Market,
    assume: Assumptions,
    new_premium: float = 0.0,
) -> float:
    """Premium less claims and expenses. Fixed expenses stay at today's level.

    new_premium is the part of the premium that comes from customers just won.
    """
    fixed = assume.expenses * market.fixed_share * today
    variable = assume.expenses * (1 - market.fixed_share) * premium
    return premium - claims - fixed - variable - market.win_cost * new_premium


def outcome(
    cars: pd.DataFrame, plan: Plan, market: Market, assume: Assumptions
) -> dict:
    """The expected result of one plan."""
    today = cars["premium"].to_numpy()
    stay = np.where(plan.removed, 0.0, market.accepted(plan.change))
    premium = (stay * today * (1 + plan.change)).sum()
    extra = np.where(plan.change > 0, 1 + market.adverse, 1.0)
    cost = cars["expected"].to_numpy() * extra * (1 + market.claims_shock)
    claims = (stay * cost).sum()
    exposure = cars["exposure"].to_numpy()

    new_premium = (plan.new_share * today * (1 + plan.change)).sum()
    new_cost = cars["expected"].to_numpy() * (1 + market.new_claims)
    new_claims = (plan.new_share * new_cost).sum() * (1 + market.claims_shock)
    before = profit_of(premium, claims, today.sum(), market, assume)
    premium, claims = premium + new_premium, claims + new_claims
    profit = profit_of(premium, claims, today.sum(), market, assume, new_premium)
    return {
        "premium": premium,
        "claims": claims,
        "loss_ratio": claims / premium if premium else np.nan,
        "profit": profit,
        "customers_kept": (stay * exposure).sum() / exposure.sum(),
        "new_cars": (plan.new_share * exposure).sum(),
        "new_profit": profit - before,  # in the first year, after the cost of winning
        "win_cost": market.win_cost * new_premium,
    }


def compare(
    cars: pd.DataFrame, plans: dict[str, Plan], market: Market, assume: Assumptions
) -> pd.DataFrame:
    rows = {name: outcome(cars, plan, market, assume) for name, plan in plans.items()}
    return pd.DataFrame(rows).T.rename_axis("plan").reset_index()


def best_plan(
    cars: pd.DataFrame,
    market: Market,
    assume: Assumptions,
    keep_at_least: float = 0.90,
    max_everyone: float = UNDO_CUT,
) -> dict:
    """Try combinations of a general increase and a cap; keep the most profitable.

    Prices never go above the walk-away price or the general increase, so this does
    not charge people more just because they are unlikely to leave.
    """
    options = product(
        np.linspace(0, max_everyone, 5), [0.0, 0.10, 0.25, 0.50, 1.00, np.inf]
    )
    best: dict = {}
    for everyone, cap in options:
        result = outcome(cars, make_plan(cars, everyone, cap), market, assume)
        allowed = result["customers_kept"] >= keep_at_least
        if allowed and (not best or result["profit"] > best["profit"]):
            best = result | {"everyone": everyone, "cap": cap}
    return best


def draw_reality(rng, market: Market, doubt: Doubt) -> tuple[Market, np.ndarray]:
    """One way the truth could differ from our estimates.

    Returns how customers really behave, and the cost errors (all cars, risk group).
    """
    accept = market.accept_10 + rng.uniform(-doubt.accept, doubt.accept)
    adverse = market.adverse + rng.uniform(0, doubt.adverse)
    size = np.array([doubt.claims, doubt.risk_group])
    error = rng.lognormal(-(size**2) / 2, size)  # 1 on average
    return replace(
        market, accept_10=float(np.clip(accept, 0, 1)), adverse=adverse
    ), error


def claim_years(
    cars: pd.DataFrame,
    models: Models,
    market: Market,
    doubt: Doubt,
    years: int,
    seed: int,
    bad_year: float = 0.05,
):
    """Random years, one at a time: each car's claims, each customer's mood, the truth.

    A customer stays if their mood, from 0 to 1, is below the share who accept.
    """
    rng = np.random.default_rng(seed)
    rate = predict(models.frequency, cars).to_numpy() * models.share
    each = models.severity.predict(cars).to_numpy()
    shape = 1 / models.severity.scale
    in_group = cars["risk_group"].to_numpy() == 1
    for _ in range(years):
        count = rng.poisson(rate)
        cost = np.zeros(len(cars))
        hit = count > 0
        cost[hit] = rng.gamma(shape * count[hit], each[hit] / shape)
        real, error = draw_reality(rng, market, doubt)
        shared = (1 + market.claims_shock) * rng.lognormal(-(bad_year**2) / 2, bad_year)
        cost *= shared * np.where(in_group, error[0] * error[1], error[0])
        yield cost, rng.random(len(cars)), real


def simulate(
    cars: pd.DataFrame,
    plans: dict[str, Plan],
    models: Models,
    market: Market,
    assume: Assumptions,
    years: int = 1000,
    bad_year: float = 0.05,
    seed: int = 1,
    doubt: Doubt | None = None,
) -> pd.DataFrame:
    """Profit of each plan in many random years, one column per plan.

    Every plan faces the same luck, so differences come from the plan. bad_year is an
    assumption: how much total claims cost swings from year to year (one std. dev.).
    With doubt, each year also draws how wrong our estimates turn out to be.
    """
    rng = np.random.default_rng(seed)
    doubt_rng = np.random.default_rng(seed + 1)  # so doubt does not change the luck
    new_rng = np.random.default_rng(seed + 2)  # and new customers have their own luck
    rate = predict(models.frequency, cars).to_numpy() * models.share
    each = models.severity.predict(cars).to_numpy()
    shape = 1 / models.severity.scale
    today = cars["premium"].to_numpy()
    in_group = cars["risk_group"].to_numpy() == 1

    profits = np.empty((years, len(plans)))
    for year in range(years):
        count = rng.poisson(rate)
        cost = np.zeros(len(cars))
        hit = count > 0
        cost[hit] = rng.gamma(shape * count[hit], each[hit] / shape)
        shared = (1 + market.claims_shock) * rng.lognormal(
            -(bad_year**2) / 2, bad_year
        )  # what every car has in common this year
        mood = rng.random(len(cars))
        real, new_extra = market, 1 + market.new_claims
        if doubt:
            real, error = draw_reality(doubt_rng, market, doubt)
            shared = shared * np.where(in_group, error[0] * error[1], error[0])
            new_extra += new_rng.uniform(-doubt.new_claims, doubt.new_claims)
        cost *= shared
        for i, plan in enumerate(plans.values()):
            stays = mood < np.where(plan.removed, 0.0, real.accepted(plan.change))
            premium = (today * (1 + plan.change))[stays].sum()
            extra = np.where(plan.change > 0, 1 + real.adverse, 1.0)
            claims = (cost * extra)[stays].sum()
            new = plan.new_share
            new_premium = (new * today * (1 + plan.change)).sum()
            if new.any():
                count = new_rng.poisson(rate * new)
                hit = count > 0
                bills = new_rng.gamma(shape * count[hit], each[hit] / shape)
                claims += (bills * np.broadcast_to(shared, len(cars))[hit]).sum() * (
                    new_extra
                )
            profits[year, i] = profit_of(
                premium + new_premium,
                claims,
                today.sum(),
                market,
                assume,
                new_premium,
            )
    return pd.DataFrame(profits, columns=list(plans))


def bell_curves(years: pd.DataFrame, points: int = 160) -> pd.DataFrame:
    """A smooth curve of how often each profit came up, one column per plan.

    This is the real shape of the simulated years (a kernel density estimate), not a
    normal curve forced onto them. The area under each curve is 1.
    """
    spread = years.std().max()
    grid = np.linspace(
        years.min().min() - spread / 2, years.max().max() + spread / 2, points
    )
    out = pd.DataFrame({"profit": grid})
    for name in years:
        x = years[name].to_numpy()
        width = max(1.06 * x.std() * len(x) ** -0.2, 1e-9)  # Silverman's rule
        z = (grid[:, None] - x) / width
        out[name] = np.exp(-(z**2) / 2).mean(axis=1) / (width * np.sqrt(2 * np.pi))
    return out


def load_cars(models: Models, vehicles: pd.DataFrame, assume: Assumptions):
    """The latest year's cars, with expected cost and walk-away price."""
    return add_prices(vehicles[vehicles["year"] == TEST_YEAR], models, assume)


def main() -> None:
    vehicles = load_vehicles()
    models, assume, market = (
        fit_models(load_claims(), vehicles),
        Assumptions(),
        Market(),
    )
    cars = load_cars(models, vehicles, assume)
    plans = standard_plans(cars)
    million = {"premium": 1e-6, "claims": 1e-6, "profit": 1e-6, "customers_kept": 100}

    losing = cars[cars["expected_profit"] < 0]
    real = losing["incurred"].sum() / losing["premium"].sum()
    print(
        f"Cars expected to lose money: {losing['exposure'].sum() / cars['exposure'].sum():.0%} "
        f"of exposure. Their real loss ratio in {TEST_YEAR} was {real:.2f}."
    )

    print(
        f"\nExpected results in TT$m, if {market.accept_10:.0%} accept a 10% increase"
    )
    table = compare(cars, plans, market, assume)
    print(
        table.assign(**{c: table[c] * m for c, m in million.items()})
        .round(2)
        .to_string(index=False)
    )

    print("\nProfit in TT$m, by the share who accept a 10% increase")
    shares = [0.0, 0.5, 0.8, 0.9, 0.95, 1.0]
    by_share = {
        f"{s:.0%}": compare(cars, plans, replace(market, accept_10=s), assume)["profit"]
        / 1e6
        for s in shares
    }
    print(pd.DataFrame(by_share).set_axis(list(plans)).round(1).to_string())

    print("\nProfit in TT$m, if things go wrong")
    tests = {
        "as planned": market,
        "accepters cost +20%": replace(market, adverse=0.20),
        "all claims +10%": replace(market, claims_shock=0.10),
        "40% of expenses fixed": replace(market, fixed_share=0.40),
    }
    wrong = {
        n: compare(cars, plans, m, assume)["profit"] / 1e6 for n, m in tests.items()
    }
    print(pd.DataFrame(wrong).set_axis(list(plans)).round(1).to_string())

    for keep in (0.95, 0.90, 0.80):
        best = best_plan(cars, market, assume, keep)
        if not best:
            print(f"\nNo plan keeps {keep:.0%} of customers")
            continue
        capped = np.isfinite(best["cap"])
        limit = f"up to {best['cap']:+.0%}" if capped else "to the walk-away price"
        print(
            f"\nBest plan keeping {keep:.0%} of customers: everyone {best['everyone']:+.1%}, "
            f"loss-making cars {limit}. Profit TT${best['profit'] / 1e6:.1f}m, "
            f"keeps {best['customers_kept']:.0%}"
        )

    years = simulate(cars, plans, models, market, assume)
    print("\n1,000 simulated years, profit in TT$m")
    summary = pd.DataFrame(
        {
            "average": years.mean() / 1e6,
            "bad year (1 in 20)": years.quantile(0.05) / 1e6,
            "chance of a profit %": 100 * (years > 0).mean(),
            "beats doing nothing %": 100 * years.gt(years["Do nothing"], axis=0).mean(),
        }
    )
    print(summary.round(1).to_string())


if __name__ == "__main__":
    main()
