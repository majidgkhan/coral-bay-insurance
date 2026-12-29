"""A score for every motor client: their history, next year, lifetime value and more.

One row per client. The score mixes three parts, each from 0 to 100:

- Price: does their price cover the claims we predict for next year? 50 is break-even.
- Lifetime value: what they earn us until they leave, compared with other clients.
- Cross-sell: what we might earn from policies they do not have yet.

Run with:  uv run python -m coral_bay.risk.customers
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from coral_bay.app.queries import run
from coral_bay.risk.frequency import TEST_YEAR
from coral_bay.risk.portfolio import Assumptions, add_prices
from coral_bay.risk.scenarios import Plan, next_year
from coral_bay.risk.severity import Models, fit_models, load_claims, load_vehicles

OTHER_LINES = ("home", "commercial property")
YOUNG = 25  # clients under this age hold fewer other policies
SPREAD = 0.40  # a predicted loss ratio this far from break-even scores 0 or 100

OWNERS_SQL = """
SELECT policy_id, customer_id FROM gold.dim_policy WHERE line_of_business = 'motor'
"""
HOLDINGS_SQL = """
SELECT customer_id, line_of_business AS line,
       CAST(sum(annual_premium) AS DOUBLE) AS price
FROM gold.dim_policy
WHERE status = 'active' AND line_of_business <> 'motor'
GROUP BY ALL
"""
LINES_SQL = """
SELECT p.line_of_business AS line,
       CAST(avg(p.annual_premium) AS DOUBLE) AS price,
       any_value(l.loss_ratio) AS loss_ratio
FROM gold.dim_policy p
JOIN (SELECT line_of_business, sum(incurred) / sum(earned_premium) AS loss_ratio
      FROM gold.loss_ratio_by_line_year GROUP BY 1) l USING (line_of_business)
WHERE p.status = 'active' AND p.line_of_business <> 'motor'
GROUP BY 1
"""


def load_owners() -> pd.DataFrame:
    return run(OWNERS_SQL)


def load_holdings() -> pd.DataFrame:
    """The other active policies each customer has."""
    return run(HOLDINGS_SQL)


def load_lines() -> pd.DataFrame:
    """Average price and loss ratio of the other kinds of policy."""
    return run(LINES_SQL)


@dataclass(frozen=True)
class Settings:
    """The user's choices. The weights need not add up to 100."""

    own_claims: float = 0.0  # how much a client's own past claims count, 0 to 1
    price: float = 50
    lifetime: float = 30
    cross_sell: float = 20
    renewal: float = 0.80  # share of clients who renew each year
    discount: float = 0.08  # money next year is worth this much less

    @property
    def years(self) -> float:
        """What a client's yearly profit is multiplied by, to get lifetime value."""
        return 1 / (1 - self.renewal / (1 + self.discount))


def history(rows: pd.DataFrame) -> pd.DataFrame:
    """Each client's past: loss ratio in each year, claims, and cost against expected."""
    by_year = rows.groupby(["customer_id", "year"])[["premium", "incurred"]].sum()
    ratio = (by_year["incurred"] / by_year["premium"]).unstack()
    ratio.columns = [f"lr_{y}" for y in ratio]
    total = rows.groupby("customer_id")[["claims", "incurred", "expected"]].sum()
    return ratio.assign(
        past_claims=total["claims"],
        own_factor=total["incurred"] / total["expected"],
    )


def predict_clients(
    cars: pd.DataFrame, past: pd.DataFrame, own_claims: float
) -> pd.DataFrame:
    """One row per client: price and predicted claims for the year ahead.

    The models judge age, car, region and use. own_claims moves that towards what the
    client's own past claims suggest: 0 ignores them, and 1 uses nothing else.
    """
    out = cars.groupby("customer_id").agg(
        region=("region", "first"),
        age=("driver_age", "max"),
        cars=("vehicle_id", "nunique"),
        price=("premium", "sum"),
        model_cost=("expected", "sum"),
        risk_group=("risk_group", "max"),
    )
    out = out.join(past)
    factor = 1 + own_claims * (out["own_factor"].fillna(1.0) - 1)
    out["cost"] = out["model_cost"] * factor
    out["model_lr"] = out["model_cost"] / out["price"]
    out["predicted_lr"] = out["cost"] / out["price"]
    return out


def error(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Tweedie deviance: a fair error for costs that are mostly zero, sometimes huge."""
    predicted = np.maximum(predicted, 1e-9)
    return float(
        np.mean(4 * actual / np.sqrt(predicted) + 4 * np.sqrt(predicted))
        - np.mean(8 * np.sqrt(actual))
    )


def best_own_claims(rows: pd.DataFrame) -> float:
    """How much past claims should count, learned from 2024 to 2025 only."""
    years = sorted(y for y in rows["year"].unique() if y < TEST_YEAR)
    if len(years) < 2:
        return 0.0
    before, after = rows[rows["year"] < years[-1]], rows[rows["year"] == years[-1]]
    past = history(before)
    actual = after.groupby("customer_id")["incurred"].sum()
    tries = np.linspace(0, 1, 21)
    errors = []
    for share in tries:
        clients = predict_clients(after, past, share)
        clients = clients[clients["own_factor"].notna()]
        errors.append(error(actual.reindex(clients.index), clients["cost"]))
    return float(tries[int(np.argmin(errors))])


def score_clients(
    cars: pd.DataFrame,
    past: pd.DataFrame,
    holdings: pd.DataFrame,
    lines: pd.DataFrame,
    settings: Settings,
    assume: Assumptions,
) -> pd.DataFrame:
    """The scorecard: one row per client, best score first."""
    out = predict_clients(cars, past, settings.own_claims)
    kept = 1 - assume.expenses
    out["yearly_profit"] = out["price"] * kept - out["cost"]
    # Dollars of claims below (+) or above (-) the average client, per TT$100 of price
    usual = out["model_cost"].sum() / out["price"].sum()
    out["demographic_points"] = 100 * (usual - out["model_lr"])

    lines = lines.set_index("line")
    held = holdings.pivot_table(index="customer_id", columns="line", values="price")
    held = held.reindex(index=out.index, columns=list(OTHER_LINES)).fillna(0.0)
    young = pd.Series(np.where(out["age"] < YOUNG, "young", "older"), out.index)
    other, chance_value = pd.Series(0.0, out.index), {}
    for line in OTHER_LINES:
        if line not in lines.index:
            chance_value[line] = pd.Series(0.0, out.index)
            continue
        margin = kept - lines.loc[line, "loss_ratio"]
        other += held[line] * margin
        # The chance to sell is the share of clients of a similar age who hold one
        chance = (held[line] > 0).groupby(young).transform("mean")
        profit = max(margin, 0) * lines.loc[line, "price"] * settings.years
        chance_value[line] = (chance * profit).where(held[line] == 0, 0.0)
    offers = pd.DataFrame(chance_value)
    out["holds"] = [
        ", ".join(line for line in OTHER_LINES if row[line]) or "motor only"
        for row in (held > 0).to_dict("records")
    ]
    out["lifetime_value"] = (out["yearly_profit"] + other) * settings.years
    out["cross_sell"] = offers.sum(axis=1)

    out["price_points"] = np.clip(
        50 + 50 * (assume.break_even - out["predicted_lr"]) / SPREAD, 0, 100
    )
    out["lifetime_points"] = 100 * out["lifetime_value"].rank(pct=True)
    out["cross_sell_points"] = 100 * out["cross_sell"].rank(pct=True)
    weights = np.array([settings.price, settings.lifetime, settings.cross_sell], float)
    parts = out[["price_points", "lifetime_points", "cross_sell_points"]].to_numpy()
    out["score"] = parts @ weights / max(weights.sum(), 1e-9)
    return out.sort_values("score", ascending=False)


LET_GO = "Fair price, or let go"
ACTIONS = {
    LET_GO: "A low score, and we expect to lose money on them",
    "Review price": "A small expected loss, but not a low score",
    "Low score, worth keeping": "Worth more than they cost over time",
    "Keep, offer more": "The most valuable fifth, with a policy to sell",
    "Keep": "They earn us money",
}


def choose(clients: pd.DataFrame, cut: float) -> pd.Series:
    """What to do with each client. A low score alone is not a reason to lose a profit."""
    worth = clients["lifetime_value"] + clients["cross_sell"]
    low = clients["score"] < cut
    best = (clients["lifetime_points"] > 80) & (clients["cross_sell"] > 0)
    names = list(ACTIONS)
    return pd.Series(
        np.select([low & (worth < 0), worth < 0, low, best], names[:4], names[4]),
        clients.index,
    )


def did_it_work(clients: pd.DataFrame, rows: pd.DataFrame, by: pd.Series):
    """Clients in five equal groups, worst first, and what each really cost.

    clients must be scored without seeing the year in rows.
    """
    real = rows.groupby("customer_id")[["premium", "incurred"]].sum()
    real = real.reindex(clients.index).fillna(0.0)
    # Most past loss ratios are zero, so share out ties at random, not in list order
    mixed = by.sample(frac=1, random_state=1)
    fifth = np.ceil(5 * mixed.rank(method="first", pct=True)).astype(int)
    total = real.groupby(fifth.reindex(real.index)).sum()
    return 100 * total["incurred"] / total["premium"]


def test_scores(
    rows: pd.DataFrame, settings: Settings, holdings, lines, assume: Assumptions
) -> pd.DataFrame:
    """Score clients as if it were the end of 2025, then look at 2026."""
    cars = rows[rows["year"] == TEST_YEAR]
    past = history(rows[rows["year"] < TEST_YEAR])
    clients = score_clients(cars, past, holdings, lines, settings, assume)
    known = clients[clients["own_factor"].notna()]
    before = rows[(rows["year"] < TEST_YEAR)].groupby("customer_id")
    ratio = before["incurred"].sum() / before["premium"].sum()
    return pd.DataFrame(
        {
            "Past loss ratio only": did_it_work(
                known, cars, -ratio.reindex(known.index)
            ),
            "Predicted loss ratio": did_it_work(known, cars, -known["predicted_lr"]),
            "Overall score": did_it_work(known, cars, known["score"]),
        }
    )


test_scores.__test__ = False  # not a pytest test


def score_book(
    cars: pd.DataFrame, owners, holdings, lines, assume: Assumptions
) -> tuple[pd.Series, pd.DataFrame]:
    """The owner of each car, and the scorecard of those owners for a full year."""
    size = cars["exposure"].to_numpy()
    yearly = cars.assign(
        premium=cars["premium"] / size, expected=cars["expected"] / size
    ).merge(owners.drop_duplicates("policy_id"), on="policy_id", how="left")
    yearly["customer_id"] = yearly["customer_id"].fillna(yearly["policy_id"])
    nothing = pd.DataFrame({"own_factor": pd.Series(dtype=float)})
    clients = score_clients(yearly, nothing, holdings, lines, Settings(), assume)
    return yearly["customer_id"], clients


def other_value(cars, owners, holdings, lines, assume: Assumptions) -> np.ndarray:
    """What each car's owner earns us in a year besides motor, shared over their cars.

    That is the profit on their other policies, and the chance of selling them more.
    """
    owner, clients = score_book(cars, owners, holdings, lines, assume)
    years = Settings().years
    whole = clients["lifetime_value"] / years - clients["yearly_profit"]
    whole += clients["cross_sell"] / years
    return owner.map(whole / owner.value_counts()).to_numpy()


def remove_lowest_scores(
    cars: pd.DataFrame,
    owners: pd.DataFrame,
    holdings: pd.DataFrame,
    lines: pd.DataFrame,
    keep: float,
    assume: Assumptions,
) -> Plan:
    """The scorecard as a plan: do not renew the lowest scores, while enough remain.

    Only clients expected to lose us money over their lifetime are removed.
    """
    size = cars["exposure"].to_numpy()
    owner, clients = score_book(cars, owners, holdings, lines, assume)
    bad = clients[clients["lifetime_value"] + clients["cross_sell"] < 0]
    share = pd.Series(size).groupby(owner.to_numpy()).sum()
    share = share.reindex(bad.index[::-1]) / size.sum()  # the lowest score first
    out = share.index[share.cumsum() <= 1 - keep + 1e-9]
    removed = owner.isin(out).to_numpy()
    return Plan(np.zeros(len(cars)), removed)


def load_rows(models: Models, vehicles: pd.DataFrame, assume: Assumptions):
    """Every car in every year, with its owner and expected cost."""
    return add_prices(vehicles.merge(load_owners(), on="policy_id"), models, assume)


def main() -> None:
    vehicles, assume = load_vehicles(), Assumptions()
    models = fit_models(load_claims(), vehicles)
    rows = load_rows(models, vehicles, assume)
    holdings, lines = load_holdings(), load_lines()
    own = best_own_claims(rows)
    print(f"Weight for a client's own past claims, learned on 2024-2025: {own:.0%}")
    settings = Settings(own_claims=own)
    print("\nClaims per TT$100 in 2026, by fifth of clients (1 = worst)")
    print(test_scores(rows, settings, holdings, lines, assume).round(0).to_string())
    clients = score_clients(
        next_year(rows, models, assume),
        history(rows),
        holdings,
        lines,
        settings,
        assume,
    )
    action = choose(clients, 30)
    print(
        clients.groupby(action)[
            [
                "price",
                "yearly_profit",
                "lifetime_value",
                "cross_sell",
                "score",
                "predicted_lr",
                "risk_group",
            ]
        ]
        .mean()
        .round(2)
        .assign(n=action.value_counts())
        .to_string()
    )
    print(clients.describe().round(1).to_string())


if __name__ == "__main__":
    main()
