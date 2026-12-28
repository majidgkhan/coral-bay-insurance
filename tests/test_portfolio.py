import numpy as np
import pandas as pd
import pytest

from coral_bay.risk.frequency import add_bands, add_risk_group
from coral_bay.risk.portfolio import (
    DETAILS,
    Assumptions,
    add_prices,
    assign_groups,
    choose_action,
    cluster_names,
    cluster_table,
    describe_groups,
    fair_prices,
    fit_groups,
    group_table,
    real_or_luck,
    which_details_matter,
)
from coral_bay.risk.severity import fit_models


@pytest.fixture(scope="module")
def data():
    """Made-up customers who all pay 5% of car value; young ones in Chaguanas cost 4x."""
    n = 30_000
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "year": rng.choice([2024, 2025, 2026], n),
            "driver_age": rng.integers(18, 70, n),
            "sum_insured": rng.integers(300, 500, n) * 1_000.0,
            "region": rng.choice(["Arima", "Chaguanas", "Siparia", "Penal-Debe"], n),
            "usage": rng.choice(["private", "commercial"], n),
            "exposure": rng.uniform(0.2, 1.0, n),
        }
    )
    df["gender"] = rng.choice(["F", "M"], n)
    df["marital_status"] = rng.choice(["single", "married"], n)
    df["income_band"] = rng.choice(["under 5k", "35k plus"], n)
    df["occupation"] = rng.choice(["clerical", "student"], n)
    df = add_risk_group(add_bands(df))
    df["premium"] = 0.05 * df["sum_insured"] * df["exposure"]
    rate = 0.25 * np.where(df["risk_group"] == 1, 4.0, 1.0)
    df["claims"] = rng.poisson(rate * df["exposure"])
    claims = df.loc[df.index.repeat(df["claims"])].reset_index(names="row")
    claims["incurred"] = rng.gamma(4.0, 0.10 * claims["sum_insured"] / 4.0)
    cost = claims.groupby("row")["incurred"].sum()
    return claims, df.assign(incurred=cost.reindex(df.index, fill_value=0.0))


def test_tree_finds_the_loss_making_group_and_describes_it(data):
    claims, vehicles = data
    tree = fit_groups(vehicles[vehicles["year"] < 2026])
    table = group_table(vehicles, tree, fit_models(claims, vehicles), Assumptions())
    worst = table.iloc[0]
    assert "aged 24 or under" in worst["who"]
    assert "Chaguanas" in worst["who"]
    assert "Arima" not in worst["who"]
    assert worst["loses_money"]
    assert worst["price_change"] > 1
    assert not table["loses_money"].iloc[1:].any()


def test_every_row_is_in_one_group_and_money_adds_up(data):
    claims, vehicles = data
    tree = fit_groups(vehicles[vehicles["year"] < 2026])
    assert set(assign_groups(tree, vehicles)) == set(describe_groups(tree))
    table = group_table(vehicles, tree, fit_models(claims, vehicles), Assumptions())
    now = vehicles[vehicles["year"] == 2026]
    assert table["premium"].sum() == pytest.approx(now["premium"].sum())
    profit = 0.75 * now["premium"].sum() - now["incurred"].sum()
    assert table["profit_now"].sum() == pytest.approx(profit)


def test_walk_away_price_gives_exactly_the_target_profit(data):
    claims, vehicles = data
    assume = Assumptions(expenses=0.30, profit=0.10)
    rows = add_prices(vehicles, fit_models(claims, vehicles), assume)
    price = rows["walk_away_price"]
    profit = price * (1 - assume.expenses) - rows["expected"]
    assert np.allclose(profit, 0.10 * price)


def test_one_bad_period_is_not_enough(data):
    claims, vehicles = data
    tree = fit_groups(vehicles[vehicles["year"] < 2026])
    lucky = vehicles.assign(
        incurred=vehicles["incurred"].where(vehicles["year"] < 2026, 0.0)
    )
    table = group_table(lucky, tree, fit_models(claims, vehicles), Assumptions())
    assert not table["loses_money"].any()


@pytest.mark.parametrize(
    ("change", "action"),
    [
        (-0.2, "Keep"),
        (0.05, "Small increase"),
        (0.50, "Offer walk-away price"),
        (1.50, "Offer walk-away price; expect most to leave"),
    ],
)
def test_actions(change, action):
    assert choose_action(change) == action


@pytest.mark.parametrize("by", [*([d] for d in DETAILS), ["Region", "Age", "Gender"]])
def test_clusters_add_up_and_keep_the_risk_group_apart(data, by):
    _, vehicles = data
    names = cluster_names(vehicles, by)
    assert ((names == "Risk group") == (vehicles["risk_group"] == 1)).all()
    table = cluster_table(vehicles, names, Assumptions())
    now = vehicles[vehicles["year"] == 2026]
    assert table["profit"].sum() == pytest.approx(
        0.75 * now["premium"].sum() - now["incurred"].sum()
    )
    assert table["profit"].is_monotonic_decreasing
    assert table.set_index("cluster").loc["Risk group", "status"] == "Loss-making"


def test_a_cluster_must_make_money_in_both_periods_to_be_profitable():
    df = pd.DataFrame(
        {
            "year": [2025, 2026] * 3,
            "exposure": 1.0,
            "premium": 100.0,
            "incurred": [50.0, 50.0, 50.0, 90.0, 90.0, 90.0],
        }
    )
    names = pd.Series(["good", "good", "changed", "changed", "bad", "bad"])
    status = cluster_table(df, names, Assumptions()).set_index("cluster")["status"]
    assert status.to_dict() == {
        "good": "Profitable",
        "changed": "Mixed",
        "bad": "Loss-making",
    }


def test_the_risk_group_is_real_and_random_details_are_luck(data):
    _, vehicles = data
    proof = real_or_luck(vehicles, cluster_names(vehicles, ["Gender", "Income"]))
    assert proof.loc["Risk group", "verdict"] == "Costs more"
    assert set(proof.drop("Risk group")["verdict"]) == {"Could be luck"}
    assert not which_details_matter(vehicles).set_index("detail").loc["Gender", "real"]


def test_a_real_difference_is_found(data):
    _, vehicles = data
    women = vehicles["gender"] == "F"
    dearer = vehicles.assign(
        incurred=vehicles["incurred"].where(~women, 1.5 * vehicles["incurred"])
    )
    verdict = real_or_luck(dearer, cluster_names(dearer, ["Gender"]))["verdict"]
    assert verdict["Women"] == "Costs more"
    assert verdict["Men"] == "Costs less"
    assert which_details_matter(dearer).set_index("detail").loc["Gender", "real"]


def test_small_clusters_get_no_verdict(data):
    _, vehicles = data
    few = vehicles.head(60)
    proof = real_or_luck(few, cluster_names(few, ["Region", "Age"]))
    assert set(proof["verdict"]) == {"Too few claims"}


def test_fair_prices_average_to_the_walk_away_price(data):
    claims, vehicles = data
    cars = add_prices(vehicles, fit_models(claims, vehicles), Assumptions())
    prices = fair_prices(cars, cluster_names(cars, ["Gender"]))
    size = cars.groupby(cluster_names(cars, ["Gender"]))["exposure"].sum()
    total = (prices["fair_price"] * size).sum()
    assert total == pytest.approx(cars["walk_away_price"].sum())
