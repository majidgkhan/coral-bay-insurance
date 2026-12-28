"""Which motor customers lose money, and what price would fix it?

A small decision tree splits customers into groups by profit, using the years before
the test year. The cost models then give each group the price it would need.

Run with:  uv run python -m coral_bay.risk.portfolio
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import NormalDist

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import chi2

from coral_bay.risk.frequency import TEST_YEAR
from coral_bay.risk.severity import (
    Models,
    expected_cost,
    fit_models,
    load_claims,
    load_vehicles,
)

FEATURES = ["driver_age", "sum_insured", "region", "usage"]

# Size of the tree: chosen by learning on 2024 and scoring on 2025
TREE = {
    "objective": "regression",
    "num_leaves": 5,
    "min_data_in_leaf": 500,
    "learning_rate": 1.0,  # one full-size tree, not many small corrections
    "cat_smooth": 0,
    "cat_l2": 0,
    "min_data_per_group": 1,
    "seed": 1,
    "deterministic": True,
    "force_row_wise": True,
    "verbosity": -1,
}


@dataclass(frozen=True)
class Assumptions:
    """Not in the data: placeholders to replace with the insurer's own numbers."""

    expenses: float = 0.25  # share of premium
    profit: float = 0.05  # target, as a share of premium

    @property
    def break_even(self) -> float:
        """The loss ratio at which profit is zero."""
        return 1 - self.expenses

    @property
    def target(self) -> float:
        """The loss ratio that leaves the target profit."""
        return 1 - self.expenses - self.profit


def features(df: pd.DataFrame) -> pd.DataFrame:
    return df[FEATURES].astype({"region": "category", "usage": "category"})


def fit_groups(past: pd.DataFrame) -> lgb.Booster:
    """One small tree that separates high from low loss ratios (claims cost / premium).

    Weighting by premium makes each group's prediction equal its real loss ratio.
    """
    data = lgb.Dataset(
        features(past),
        label=past["incurred"] / past["premium"],
        weight=past["premium"],
    )
    return lgb.train(TREE, data, num_boost_round=1)


def assign_groups(tree: lgb.Booster, df: pd.DataFrame) -> np.ndarray:
    return tree.predict(features(df), pred_leaf=True).ravel()


def describe_groups(tree: lgb.Booster) -> dict[int, str]:
    """Turn each path through the tree into a sentence."""
    names = tree.feature_name()
    categories = dict(zip(["region", "usage"], tree.pandas_categorical, strict=True))
    found: dict[int, str] = {}

    def walk(node: dict, limits: dict) -> None:
        if "leaf_index" in node:
            found[node["leaf_index"]] = to_words(limits)
            return
        if "split_feature" not in node:  # the tree found nothing worth splitting
            found[0] = to_words(limits)
            return
        name = names[node["split_feature"]]
        if name in categories:
            chosen = {categories[name][int(i)] for i in node["threshold"].split("||")}
            allowed = limits.get(name, set(categories[name]))
            left, right = allowed & chosen, allowed - chosen
        else:
            low, high = limits.get(name, (-np.inf, np.inf))
            cut = node["threshold"]
            left, right = (low, min(high, cut)), (max(low, cut), high)
        walk(node["left_child"], limits | {name: left})
        walk(node["right_child"], limits | {name: right})

    def to_words(limits: dict) -> str:
        words = []
        if "driver_age" in limits:
            words.append(range_words(*limits["driver_age"], "aged {:.0f}", 1))
        if "sum_insured" in limits:
            words.append(range_words(*limits["sum_insured"], "car TT${:,.0f}", 1_000))
        for name in ("region", "usage"):
            if name in limits:
                chosen, every = limits[name], len(categories[name])
                many = len(chosen) > every / 2
                words.append(
                    f"{len(chosen)} other {name}s"
                    if many
                    else ", ".join(sorted(chosen))
                )
        return "; ".join(words) or "everyone"

    def range_words(low: float, high: float, text: str, step: int) -> str:
        # Values are whole steps, so "over 22.5" means "23 or more"
        first = np.floor(low / step + 1) * step if np.isfinite(low) else None
        last = np.floor(high / step) * step if np.isfinite(high) else None
        if first is None:
            return text.format(last) + " or under"
        if last is None:
            return text.format(first) + " or over"
        return text.format(first) + " to " + text.format(last).split()[-1]

    walk(tree.dump_model()["tree_info"][0]["tree_structure"], {})
    return found


def add_prices(
    vehicles: pd.DataFrame, models: Models, assume: Assumptions
) -> pd.DataFrame:
    """Expected cost, expected profit and the walk-away price of every row."""
    return set_prices(
        vehicles.assign(expected=expected_cost(vehicles, *models)), assume
    )


def set_prices(vehicles: pd.DataFrame, assume: Assumptions) -> pd.DataFrame:
    """The part of add_prices that depends on the assumptions; needs expected cost."""
    return vehicles.assign(
        expected_profit=vehicles["premium"] * (1 - assume.expenses)
        - vehicles["expected"],
        walk_away_price=vehicles["expected"] / assume.target,
    )


def choose_action(change: float) -> str:
    """What to do with a group, from the price change it needs to reach the target."""
    if change <= 0:
        return "Keep"
    if change <= 0.10:
        return "Small increase"
    if change <= 1.00:
        return "Offer walk-away price"
    return "Offer walk-away price; expect most to leave"


def tree_questions(tree: lgb.Booster) -> dict:
    """The tree as nested yes-or-no questions, to draw how the groups were found.

    A question has "ask", "yes" and "no". A group at the end has "loss_ratio", learned
    from the years before the test year.
    """
    names = tree.feature_name()
    regions, usages = tree.pandas_categorical

    def ask(node: dict) -> str:
        name, cut = names[node["split_feature"]], node["threshold"]
        if name == "driver_age":
            return f"Is the driver {np.floor(cut):.0f} or under?"
        if name == "sum_insured":
            return f"Is the car worth TT${np.floor(cut / 1000) * 1000:,.0f} or less?"
        values = regions if name == "region" else usages
        chosen = [values[int(i)] for i in cut.split("||")]
        return f"Is the {name} {' or '.join(chosen)}?"

    def walk(node: dict) -> dict:
        if "split_feature" not in node:
            return {"loss_ratio": node["leaf_value"]}
        return {
            "ask": ask(node),
            "yes": walk(node["left_child"]),
            "no": walk(node["right_child"]),
        }

    return walk(tree.dump_model()["tree_info"][0]["tree_structure"])


def group_table(
    vehicles: pd.DataFrame,
    tree: lgb.Booster,
    models: Models,
    assume: Assumptions,
) -> pd.DataFrame:
    """One row per group: how it did before and in the test year, and what to do."""
    df = add_prices(vehicles, models, assume)
    df["group"] = assign_groups(tree, df)
    past = df[df["year"] < TEST_YEAR].groupby("group")[["premium", "incurred"]].sum()
    now = (
        df[df["year"] == TEST_YEAR]
        .groupby("group")[
            ["exposure", "premium", "incurred", "expected", "walk_away_price"]
        ]
        .sum()
        .reindex(past.index, fill_value=0.0)
    )
    out = pd.DataFrame(
        {
            "who": pd.Series(describe_groups(tree)),
            "vehicle_years": now["exposure"],
            "premium": now["premium"],
            "loss_ratio_before": past["incurred"] / past["premium"],
            "loss_ratio_now": now["incurred"] / now["premium"],
            "expected_loss_ratio": now["expected"] / now["premium"],
            "profit_now": now["premium"] * (1 - assume.expenses) - now["incurred"],
            "price_change": now["walk_away_price"] / now["premium"] - 1,
        }
    )
    # One bad year can be bad luck, so a group must lose money in both periods
    out["loses_money"] = (out["loss_ratio_before"] > assume.break_even) & (
        out["loss_ratio_now"] > assume.break_even
    )
    out["action"] = out["price_change"].map(choose_action)
    return out.sort_values("loss_ratio_before", ascending=False).reset_index(drop=True)


RISK_CLUSTER = "Risk group"
ENOUGH_CLAIMS = 30  # with fewer claims than this, a cluster tells us very little


def _age(df: pd.DataFrame) -> pd.Series:
    labels = ["Under 25", "25 to 39", "40 to 59", "60 or over"]
    cuts = [0, 25, 40, 60, np.inf]
    return pd.cut(df["driver_age"], cuts, right=False, labels=labels)


def _car_value(df: pd.DataFrame) -> pd.Series:
    labels = ["low value car", "mid value car", "high value car"]
    cuts = [0, 150_000, 250_000, np.inf]
    return pd.cut(df["sum_insured"], cuts, right=False, labels=labels)


def _wealth(df: pd.DataFrame) -> pd.Series:
    """Net worth is not in the data: top income and a high value car stand in for it."""
    rich = (df["income_band"] == "35k plus") & (df["sum_insured"] >= 250_000)
    return rich.map({True: "Likely wealthy", False: "Not likely wealthy"})


# What a customer can be described by, and how to work it out
DETAILS: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "Region": lambda df: df["region"],
    "Age": _age,
    "Car value": _car_value,
    "Gender": lambda df: df["gender"].map({"F": "Women", "M": "Men"}),
    "Marital status": lambda df: df["marital_status"].str.capitalize(),
    "Income": lambda df: "Earns " + df["income_band"],
    "Occupation": lambda df: df["occupation"].str.capitalize(),
    "Vehicle use": lambda df: df["usage"].str.capitalize() + " use",
    "Likely wealthy": _wealth,
}


def cluster_names(df: pd.DataFrame, by: Sequence[str] = ("Region",)) -> pd.Series:
    """The cluster of every car, from one or more details, such as Region and Age.

    The risk group is always a cluster of its own. Left inside the others, it would
    make good customers there look unprofitable.
    """
    first, *others = (DETAILS[detail](df).astype(str) for detail in by)
    names = first.str.cat(others, sep=", ") if others else first
    return names.mask(df["risk_group"] == 1, RISK_CLUSTER)


def _against_the_rest(vehicles: pd.DataFrame, names: pd.Series) -> pd.DataFrame:
    """How far each cluster's claims are from what its premium should bring.

    "Should" is the average outside the risk group in the same year. score is that
    distance measured in units of ordinary luck: beyond about 2 or 3 is unusual.

    Luck is measured on all customers, not inside each cluster. A small cluster that
    was lucky also looks steady, so judging it by its own ups and downs would be unfair.
    """
    normal = vehicles["risk_group"] == 0
    rest = vehicles[normal].groupby("year")
    average = rest["incurred"].sum() / rest["premium"].sum()
    extra = vehicles["incurred"] - vehicles["year"].map(average) * vehicles["premium"]
    # Dearer cars and longer cover bring bigger swings
    size = vehicles["premium"] * vehicles["sum_insured"]
    swing = (extra[normal] ** 2).sum() / size[normal].sum()
    out = (
        vehicles.assign(extra=extra, luck=swing * size)
        .groupby(names)[["claims", "premium", "incurred", "extra", "luck"]]
        .sum()
    )
    return out.assign(
        cost_per_100=100 * out["incurred"] / out["premium"],
        score=out["extra"] / np.sqrt(out["luck"]),
    )


def real_or_luck(vehicles: pd.DataFrame, names: pd.Series) -> pd.DataFrame:
    """Does each cluster really cost more or less than its price suggests?

    With many clusters some look special by chance, so the more clusters there are,
    the stronger the proof must be (a Bonferroni correction).
    """
    out = _against_the_rest(vehicles, names)
    proof = NormalDist().inv_cdf(1 - 0.05 / (2 * len(out)))
    out["verdict"] = np.select(
        [out["claims"] < ENOUGH_CLAIMS, out["score"] > proof, out["score"] < -proof],
        ["Too few claims", "Costs more", "Costs less"],
        "Could be luck",
    )
    return out.rename_axis("cluster")[["claims", "cost_per_100", "verdict"]]


def which_details_matter(vehicles: pd.DataFrame) -> pd.DataFrame:
    """For each detail alone: its cheapest and dearest groups, and if the gap is real.

    The risk group is left out, because we already know about it.
    """
    others = vehicles[vehicles["risk_group"] == 0]
    found = []
    for detail in DETAILS:
        groups = _against_the_rest(others, cluster_names(others, [detail]))
        groups = groups[groups["claims"] >= ENOUGH_CLAIMS].sort_values("cost_per_100")
        if len(groups) < 2:
            continue
        chance = chi2.sf((groups["score"] ** 2).sum(), len(groups) - 1)
        found.append(
            {
                "detail": detail,
                "cheapest": groups.index[0],
                "cheapest_cost": groups["cost_per_100"].iloc[0],
                "dearest": groups.index[-1],
                "dearest_cost": groups["cost_per_100"].iloc[-1],
                "chance": chance,
                "real": chance < 0.05 / len(DETAILS),
            }
        )
    return pd.DataFrame(found)


def fair_prices(cars: pd.DataFrame, names: pd.Series) -> pd.DataFrame:
    """The average yearly price of each cluster now, and the one that would be fair."""
    total = cars.groupby(names)[["exposure", "premium", "walk_away_price"]].sum()
    return pd.DataFrame(
        {
            "price_now": total["premium"] / total["exposure"],
            "fair_price": total["walk_away_price"] / total["exposure"],
        }
    ).rename_axis("cluster")


def cluster_table(
    vehicles: pd.DataFrame, names: pd.Series, assume: Assumptions
) -> pd.DataFrame:
    """Actual profit of each cluster, before and in the test year, best first."""

    def period(rows: pd.Series) -> pd.DataFrame:
        cols = vehicles.loc[rows, ["exposure", "premium", "incurred"]]
        out = cols.groupby(names[rows]).sum()
        out["profit"] = out["premium"] * (1 - assume.expenses) - out["incurred"]
        return out.assign(margin=out["profit"] / out["premium"])

    now = period(vehicles["year"] == TEST_YEAR)
    before = period(vehicles["year"] < TEST_YEAR).reindex(now.index)
    out = now.assign(margin_before=before["margin"])
    # One good or bad year can be luck, so both periods must agree
    out["status"] = "Mixed"
    out.loc[(out["margin"] > 0) & (out["margin_before"] > 0), "status"] = "Profitable"
    out.loc[(out["margin"] < 0) & (out["margin_before"] < 0), "status"] = "Loss-making"
    return (
        out.rename_axis("cluster").sort_values("profit", ascending=False).reset_index()
    )


def main() -> None:
    claims, vehicles = load_claims(), load_vehicles()
    assume = Assumptions()
    tree = fit_groups(vehicles[vehicles["year"] < TEST_YEAR])
    table = group_table(vehicles, tree, fit_models(claims, vehicles), assume)

    print(
        f"Assumed: expenses {assume.expenses:.0%} and target profit {assume.profit:.0%} "
        f"of premium.\nBreak-even loss ratio {assume.break_even:.2f}, "
        f"target {assume.target:.2f}. 'now' is {TEST_YEAR}."
    )
    for row in table.itertuples():
        print(f"\n{row.who}")
        print(
            f"  Premium TT${row.premium / 1e6:.1f}m, profit TT${row.profit_now / 1e6:.1f}m, "
            f"{row.vehicle_years:,.0f} vehicle-years"
        )
        print(
            f"  Loss ratio: before {row.loss_ratio_before:.2f}, now {row.loss_ratio_now:.2f}, "
            f"expected {row.expected_loss_ratio:.2f}"
        )
        print(
            f"  Loses money in both periods: {'YES' if row.loses_money else 'no'}. "
            f"Price change to reach target: {row.price_change:+.0%}. {row.action}"
        )
    print(f"\nAll motor: profit TT${table['profit_now'].sum() / 1e6:.1f}m")


if __name__ == "__main__":
    main()
