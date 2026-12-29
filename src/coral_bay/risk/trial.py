"""Plan a fair trial: how do good customers react to a price increase?

Similar customers are put into groups at random. One group's prices stay the same, one
goes up by 5% and one by 10%. Because only the price differs, a difference in renewals
that is too big for luck must come from the price.

Run with:  uv run python -m coral_bay.risk.trial     (writes docs/trial_plan.md)
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from coral_bay.app.queries import run
from coral_bay.risk.frequency import TEST_YEAR, add_bands, add_risk_group, predict
from coral_bay.risk.portfolio import Assumptions, add_prices
from coral_bay.risk.severity import Models, fit_models, load_claims, load_vehicles

RISES = (0.0, 0.05, 0.10)
NAMES = ("No increase", "Up 5%", "Up 10%")
FALSE_ALARM = 0.05  # how often luck alone may look like a real difference
CHANCE = 0.80  # how often a real difference of the chosen size is noticed
DROP = 0.04  # the smallest fall in renewals worth noticing: 4 in every 100
WAIT = 2  # months before the first renewals in the trial, for legal to review it
PLAN_FILE = Path("docs/trial_plan.md")

# Of the motor policies that reached their end date, how many were renewed?
RENEWALS_SQL = """
SELECT year(p.end_date) AS year, count(*) AS ended,
       avg(CASE WHEN p.status = 'renewed' THEN 1.0 ELSE 0.0 END) AS renewed,
       coalesce(median(r.annual_premium / p.annual_premium) - 1, 0) AS price_change
FROM gold.dim_policy p
LEFT JOIN gold.dim_policy r ON r.renewal_of = p.policy_id
WHERE p.line_of_business = 'motor' AND p.status IN ('renewed', 'lapsed')
GROUP BY 1 ORDER BY 1
"""
END_DATES_SQL = """
SELECT policy_id, end_date FROM gold.dim_policy
WHERE line_of_business = 'motor' AND status = 'active'
"""


def load_renewals() -> pd.DataFrame:
    return run(RENEWALS_SQL)


def load_end_dates() -> pd.DataFrame:
    return run(END_DATES_SQL)


@dataclass(frozen=True)
class Book:
    """The good customers who could join, on average."""

    customers: int
    price: float  # yearly price of one customer
    loss_ratio: float  # expected claims for each dollar of price
    renewal: float  # share who renew today
    cars: float  # per customer
    claim_rate: float  # claims per car per year


def eligible(vehicles: pd.DataFrame, models: Models, assume: Assumptions):
    """Active customers we expect to make a profit on, priced for their next year.

    One row per policy. Anyone with a car in the risk group is left out: their price has
    to change anyway.
    """
    now = vehicles[(vehicles["year"] == TEST_YEAR) & (vehicles["status"] == "active")]
    nxt = now.assign(
        driver_age=now["driver_age"] + 1,
        premium=now["premium"] / now["exposure"],
        exposure=1.0,
    )
    cars = add_prices(add_risk_group(add_bands(nxt)), models, assume)
    cars["expected_claims"] = predict(models.frequency, cars) * models.share
    out = cars.groupby("policy_id", as_index=False).agg(
        region=("region", "first"),
        cars=("exposure", "sum"),
        price=("premium", "sum"),
        expected=("expected", "sum"),
        expected_claims=("expected_claims", "sum"),
        profit=("expected_profit", "sum"),
        risk_group=("risk_group", "max"),
    )
    keep = (out["profit"] >= 0) & (out["risk_group"] == 0)
    return out[keep].drop(columns=["profit", "risk_group"]).reset_index(drop=True)


def describe(customers: pd.DataFrame, renewal: float) -> Book:
    return Book(
        customers=len(customers),
        price=customers["price"].mean(),
        loss_ratio=customers["expected"].sum() / customers["price"].sum(),
        renewal=renewal,
        cars=customers["cars"].mean(),
        claim_rate=customers["expected_claims"].sum() / customers["cars"].sum(),
    )


def customers_needed(renewal: float, drop: float) -> int:
    """Customers in each group, to notice a fall in renewals of this size."""
    lower = renewal - drop
    spread = renewal * (1 - renewal) + lower * (1 - lower)
    z = norm.ppf(1 - FALSE_ALARM / 2) + norm.ppf(CHANCE)
    return int(np.ceil(z**2 * spread / drop**2))


def chance_of_noticing(each: float, renewal: float, drop: float) -> float:
    """How often a trial this big would notice a fall of this size."""
    lower = renewal - drop
    noise = np.sqrt((renewal * (1 - renewal) + lower * (1 - lower)) / each)
    return float(norm.cdf(drop / noise - norm.ppf(1 - FALSE_ALARM / 2)))


def chance_of_noticing_claims(cars: float, rate: float, extra: float) -> float:
    """The same for extra claims, after one year of watching this many cars a group.

    It compares the number of claims. Their cost varies far more, so needs more cars.
    """
    noise = np.sqrt(1 / (cars * rate) + 1 / (cars * rate * (1 + extra)))
    return float(norm.cdf(np.log1p(extra) / noise - norm.ppf(1 - FALSE_ALARM / 2)))


def extra_claims_allowed(
    rise: float, drop: float, book: Book, assume: Assumptions
) -> float:
    """How much more the remaining customers may claim before the increase loses money.

    drop is how many fewer customers renew, as a share of all: 0.05 is 5 in every 100.
    """
    kept = 1 - assume.expenses
    now = kept - book.loss_ratio  # profit on each dollar of price today
    stay = (book.renewal - drop) / book.renewal
    return ((1 + rise) * kept - now / stay) / book.loss_ratio - 1


def trial_effect(
    each: int, accept_10: float, extra: float, book: Book, assume: Assumptions
) -> float:
    """Change in a year's profit from running the trial.

    accept_10 is the share of renewing customers who still renew after a 10% increase, and
    extra is how much more they then claim. Both are smaller for a 5% increase.
    """
    kept, total = 1 - assume.expenses, 0.0
    for rise in RISES[1:]:
        size = rise / 0.10
        after = accept_10**size * (
            (1 + rise) * kept - book.loss_ratio * (1 + extra * size)
        )
        total += each * book.renewal * book.price * (after - (kept - book.loss_ratio))
    return total


def next_to_renew(customers: pd.DataFrame, start: pd.Period, total: int):
    """The first customers to reach their renewal date from the start month on."""
    ends = customers["end_date"].dt.to_period("M")
    return customers[ends >= start].sort_values(["end_date", "policy_id"]).head(total)


def assign_groups(customers: pd.DataFrame, seed: int = 1) -> pd.DataFrame:
    """Share customers out fairly between the three groups.

    They are lined up by region and price, then every three neighbours are put into the
    three groups at random. So the groups start out alike.
    """
    blocks = len(customers) // len(RISES)
    chosen = customers.head(blocks * len(RISES)).sort_values(["region", "price"])
    order = np.tile(np.arange(len(RISES)), (blocks, 1))
    order = np.random.default_rng(seed).permuted(order, axis=1).ravel()
    return chosen.assign(
        group=np.array(NAMES)[order],
        new_price=chosen["price"] * (1 + np.array(RISES)[order]),
    )


def balance(groups: pd.DataFrame) -> pd.DataFrame:
    """Are the groups alike before the trial starts?"""
    total = groups.groupby("group")[["cars", "price", "expected"]].sum()
    count = groups.groupby("group").size()
    return pd.DataFrame(
        {
            "customers": count,
            "price": total["price"] / count,
            "claims_per_100": 100 * total["expected"] / total["price"],
        }
    ).reindex(NAMES)


def one_page(
    book: Book, drop: float, each: int, groups: pd.DataFrame, assume: Assumptions
) -> str:
    """The plan in words a manager can approve."""
    good, bad = (
        trial_effect(each, accept, extra, book, assume) / 1e6
        for accept, extra in ((0.90, 0.0), (0.70, 0.20))
    )
    renew = 100 * book.renewal
    share = 3 * each / book.customers
    cars = book.customers / 3 * book.renewal * book.cars
    claims_chance = chance_of_noticing_claims(cars, book.claim_rate, 0.10)

    def limit(fall: float) -> float:
        return 100 * extra_claims_allowed(0.10, fall, book, assume)

    def signed(x: float) -> str:
        return f"{'+' if x >= 0 else '−'}TT${abs(x):.1f}m"

    first, last = (f"{d:%B %Y}" for d in groups["end_date"].agg(["min", "max"]))
    return f"""# Trial plan: how do good customers react to a price increase?

*Coral Bay Insurance is fictional and all data is synthetic. Assumes expenses are
{100 * assume.expenses:.0f}% of the price.*

## The question

Could we raise prices for good motor customers without losing the profit they bring? We do not
know, because we have never raised prices. This trial would tell us how many leave.

## The trial

At renewal, {3 * each:,} good customers ({100 * share:.0f}% of them) are put into three equal groups
**at random**.

| Group | Customers | Price at renewal |
| --- | --- | --- |
| No increase | {each:,} | Stays the same |
| Up 5% | {each:,} | 5% higher |
| Up 10% | {each:,} | 10% higher |

- **Why random?** So the groups are alike, and only the price can explain a real difference.
- **Why this many?** About {renew:.0f} in 100 customers renew today. If a 10% increase makes that fall
  by {100 * drop:.0f} or more, we would notice about {10 * CHANCE:.0f} times in 10.
- **When?** Renewals from {first} to {last}.
- **Who is left out?** The risk group, and customers we already expect to lose money on.

## What it could cost

| If... | Effect on a year's profit |
| --- | --- |
| 10 in 100 renewing customers leave after a 10% increase, and claims stay the same | {signed(good)} |
| 30 in 100 leave, and those who stay claim 20% more | {signed(bad)} |

## What would change our decision

A 10% increase is worth it only if the customers who stay do not claim much more:

| Renewals fall from {renew:.0f} in 100 to | The most extra claims we can afford |
| --- | --- |
| {renew:.0f} (nobody leaves) | {limit(0):.0f}% |
| {renew - 4:.0f} | {limit(0.04):.0f}% |
| {renew - 8:.0f} | {limit(0.08):.0f}% |
| {renew - 16:.0f} | {limit(0.16):.0f}% |

Decide only when the trial is complete. Stopping as soon as the result looks good would let luck
decide. Stop early only to protect customers or to prevent a serious loss.

So extra claims matter more than customers leaving.

## What it cannot tell us

**Whether those who stay claim a little more.** Claims are rare and vary a lot. Even with every good
customer in the trial, one year would have only about a {100 * claims_chance:.0f}% chance of noticing 10% more
claims. So this trial answers the first question, not both. For an early clue, check whether the
customers who left had fewer past claims than those who stayed. If the trial goes well, raise
prices in small steps and keep watching claims.

## Before we start

1. **Legal** confirms that charging similar customers different prices is allowed.
2. **Customer service** agrees what to say to customers who ask why their price went up.
3. **Finance** confirms the real expense figure.
4. **Pricing** writes down the question, the group sizes and the decision rule, and does not change
   them afterwards.
"""


def main() -> None:
    vehicles, assume = load_vehicles(), Assumptions()
    customers = eligible(vehicles, fit_models(load_claims(), vehicles), assume)
    customers = customers.merge(load_end_dates(), on="policy_id")
    renewals = load_renewals()
    print(renewals.round(3).to_string(index=False))
    book = describe(customers, renewals["renewed"].iloc[-1])
    each = customers_needed(book.renewal, DROP)
    months = sorted(customers["end_date"].dt.to_period("M").unique())
    groups = assign_groups(next_to_renew(customers, months[WAIT], 3 * each))
    print(balance(groups).round(1))
    PLAN_FILE.write_text(one_page(book, DROP, each, groups, assume))
    print(f"Wrote {PLAN_FILE}")


if __name__ == "__main__":
    main()
