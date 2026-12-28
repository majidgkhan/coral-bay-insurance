from dataclasses import replace
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
import pytest

from coral_bay.risk import scenarios
from coral_bay.risk.portfolio import Assumptions
from coral_bay.risk.scenarios import (
    Doubt,
    Market,
    add_other_policies,
    bell_curves,
    best_plan,
    cluster_plan,
    compare,
    is_protected,
    make_plan,
    outcome,
    renewal_list,
    simulate,
    standard_plans,
)

ASSUME = Assumptions(expenses=0.25, profit=0.05)


def cars(n=1):
    """A good car (loss ratio 0.5) and a bad one (1.4), both paying 100, n times over."""
    df = pd.DataFrame(
        {"exposure": 1.0, "premium": 100.0, "expected": [50.0, 140.0] * n}
    ).assign(risk_group=0)
    return df.assign(
        expected_profit=0.75 * df["premium"] - df["expected"],
        walk_away_price=df["expected"] / 0.70,
    )


def test_only_loss_making_cars_are_repriced():
    plan = make_plan(cars())
    assert plan.change == pytest.approx([0.0, 1.0])
    assert make_plan(cars(), cap=0.25).change == pytest.approx([0.0, 0.25])
    assert make_plan(cars(), everyone=0.1).change == pytest.approx([0.1, 1.0])
    assert make_plan(cars(), phase=0.5).change == pytest.approx([0.0, 0.5])


def test_acceptance_falls_with_the_size_of_the_increase():
    share = Market(accept_10=0.9).accepted(np.array([-0.1, 0.0, 0.1, 0.2]))
    assert share == pytest.approx([1, 1, 0.9, 0.81])
    nobody = Market(accept_10=0.0).accepted(np.array([0.0, 0.1]))
    assert list(nobody) == [1, 0]


def test_profit_by_hand():
    plans = standard_plans(cars())
    table = compare(cars(), plans, Market(accept_10=1.0), ASSUME).set_index("plan")
    assert table.loc["Do nothing", "profit"] == pytest.approx(25 - 65)
    assert table.loc["Remove loss-making cars", "profit"] == pytest.approx(25)
    # The bad car now pays 200: 200 - 140 claims - 50 expenses = 10, the 5% target
    assert table.loc["Walk-away price: all loss-making", "profit"] == pytest.approx(
        25 + 10
    )


def test_walk_away_price_is_never_worse_than_removing():
    """The key promise: if nobody accepts we are where removing would have left us."""
    plans = standard_plans(cars())
    for share in (0.0, 0.3, 0.7, 1.0):
        table = compare(cars(), plans, Market(accept_10=share), ASSUME)
        profit = table.set_index("plan")["profit"]
        assert (
            profit["Walk-away price: all loss-making"]
            >= profit["Remove loss-making cars"] - 1e-9
        )
        assert profit["Remove loss-making cars"] > profit["Do nothing"]


def test_the_promise_can_break_when_only_costly_drivers_accept():
    plans = standard_plans(cars())
    market = Market(accept_10=1.0, adverse=0.20)
    profit = compare(cars(), plans, market, ASSUME).set_index("plan")["profit"]
    assert (
        profit["Walk-away price: all loss-making"] < profit["Remove loss-making cars"]
    )


def test_fixed_expenses_stay_when_customers_leave():
    remove = standard_plans(cars())["Remove loss-making cars"]
    result = outcome(cars(), remove, Market(fixed_share=0.4), ASSUME)
    # 100 premium - 50 claims - 15 variable - 20 fixed (still based on 200 premium)
    assert result["profit"] == pytest.approx(15)


def test_best_plan_respects_the_limit_on_customers():
    market = Market(accept_10=0.9)
    free = best_plan(cars(), market, ASSUME, keep_at_least=0.0)
    tight = best_plan(cars(), market, ASSUME, keep_at_least=0.95)
    assert tight["customers_kept"] >= 0.95
    assert free["profit"] >= tight["profit"]
    assert best_plan(cars(), market, ASSUME, keep_at_least=1.01) == {}


def test_simulated_average_matches_the_expected_result(monkeypatch):
    df = cars(2_000)
    monkeypatch.setattr(scenarios, "predict", lambda model, d: pd.Series(0.5, d.index))
    severity = SimpleNamespace(scale=1.0, predict=lambda d: d["expected"] / 0.4)
    models = SimpleNamespace(frequency=None, severity=severity, share=0.8)
    plans, market = standard_plans(df), replace(Market(), adverse=0.1)
    years = simulate(df, plans, models, market, ASSUME, years=300)
    expected = compare(df, plans, market, ASSUME).set_index("plan")["profit"]
    premium = df["premium"].sum()
    assert np.allclose(years.mean() / premium, expected / premium, atol=0.01)


def test_risk_group_only_leaves_other_loss_making_cars_alone():
    df = pd.concat([cars(), cars().assign(risk_group=1)], ignore_index=True)
    plan = make_plan(df, risk_group_only=True)
    assert plan.change == pytest.approx([0, 0, 0, 1.0])


def test_renewal_list_prices_the_next_year_at_the_renewal_age(monkeypatch):
    vehicles = pd.DataFrame(
        {
            "policy_id": ["turns 25", "stays young", "ended"],
            "vehicle_id": ["a", "b", "c"],
            "status": ["active", "active", "lapsed"],
            "year": 2026,
            "driver_age": [24, 20, 20],
            "sum_insured": 400_000.0,
            "region": "Chaguanas",
            "usage": "private",
            "exposure": 0.5,
            "premium": 50.0,
        }
    )
    monkeypatch.setattr(
        "coral_bay.risk.portfolio.expected_cost",
        lambda df, *models: 50.0 + 90.0 * df["risk_group"],
    )
    out = renewal_list(vehicles, (), ASSUME)
    assert list(out["policy_id"]) == ["stays young"]
    row = out.iloc[0]
    assert (row["price_now"], row["new_price"]) == (100, 200)
    assert (row["age_at_renewal"], row["change_percent"]) == (21, 100)


def test_a_plan_that_risks_profitable_customers_is_not_protected():
    df, market = cars(), Market()
    assert is_protected(df, make_plan(df), market, ASSUME)
    assert is_protected(
        df, standard_plans(df)["Remove loss-making cars"], market, ASSUME
    )
    # Today loses 40, so losing every customer (0) looks "better", but is no protection
    assert not is_protected(df, make_plan(df, everyone=0.1), market, ASSUME)


def test_other_policies_lists_only_active_policies_of_the_same_customer(
    tmp_path, monkeypatch
):
    path = tmp_path / "wh.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE SCHEMA gold")
        con.execute(
            "CREATE TABLE gold.dim_policy AS SELECT * FROM (VALUES "
            "('M1', 'A', 'motor', 'active'), ('H1', 'A', 'home', 'active'), "
            "('C1', 'A', 'commercial property', 'active'), "
            "('M2', 'B', 'motor', 'active'), ('H2', 'B', 'home', 'lapsed'), "
            "('M3', 'C', 'motor', 'active')"
            ") t(policy_id, customer_id, line_of_business, status)"
        )
    monkeypatch.setenv("CORAL_BAY_WAREHOUSE", str(path))
    # M1 is there twice: two cars on one policy must stay two rows
    out = add_other_policies(pd.DataFrame({"policy_id": ["M1", "M1", "M2", "M3"]}))
    both = "commercial property, home"
    assert list(out["other_policies"]) == [both, both, "none", "none"]


def test_doubt_widens_the_range_and_no_doubt_changes_nothing(monkeypatch):
    df = cars(2_000).assign(risk_group=[0, 1] * 2_000)
    monkeypatch.setattr(scenarios, "predict", lambda model, d: pd.Series(0.5, d.index))
    severity = SimpleNamespace(scale=1.0, predict=lambda d: d["expected"] / 0.4)
    models = SimpleNamespace(frequency=None, severity=severity, share=0.8)
    plans = {"Do nothing": standard_plans(df)["Do nothing"], "Plan": make_plan(df)}

    def years(doubt):
        return simulate(df, plans, models, Market(), ASSUME, years=400, doubt=doubt)

    sure, unsure = years(None), years(Doubt())
    pd.testing.assert_frame_equal(sure, years(Doubt(0, 0, 0, 0)))
    assert (unsure.std() > 1.5 * sure.std()).all()
    # Cost errors are 1 on average, so doing nothing keeps its average profit
    gap = unsure["Do nothing"].mean() - sure["Do nothing"].mean()
    assert abs(gap) / df["premium"].sum() < 0.03


def test_cluster_plan_gives_each_cluster_its_own_treatment():
    df = cars(4)  # good, bad, good, bad, ...
    names = pd.Series(["fix", "fix", "raise", "raise", "stop", "stop", "keep", "keep"])
    plan = cluster_plan(df, names, ["fix"], ["stop"], ["raise"], rise_by=0.05)
    assert plan.change == pytest.approx([0, 1.0, 0.05, 0.05, 0, 0, 0, 0])
    assert list(plan.removed) == [False] * 4 + [True] * 2 + [False] * 2
    capped = cluster_plan(df, names, ["fix"], cap=0.25, everyone=0.10)
    assert capped.change == pytest.approx([0.10, 0.25] + [0.10] * 6)


def test_bell_curves_have_area_one_and_peak_near_the_average():
    draws = np.random.default_rng(1).normal([20.0, -5.0], [5.0, 10.0], (4_000, 2))
    bells = bell_curves(pd.DataFrame(draws, columns=["Plan", "Nothing"]))
    for name, middle in (("Plan", 20), ("Nothing", -5)):
        assert np.trapezoid(bells[name], bells["profit"]) == pytest.approx(1, abs=0.01)
        assert bells.loc[bells[name].idxmax(), "profit"] == pytest.approx(middle, abs=3)


def test_growth_by_hand():
    names = pd.Series(["good", "bad"])
    plan = cluster_plan(cars(), names, grow=["good"], grow_by=0.10)
    market = Market(win_cost=0.20, new_claims=0.10)
    result = outcome(cars(), plan, market, ASSUME)
    # A tenth of a car: 10 premium, 5.5 claims, 2.5 expenses, 2 to win them
    assert result["new_profit"] == pytest.approx(10 - 5.5 - 2.5 - 2)
    assert result["new_cars"] == pytest.approx(0.1)
    assert result["customers_kept"] == 1
    assert is_protected(cars(), plan, market, ASSUME)


def test_growing_a_bad_cluster_is_not_protected():
    names = pd.Series(["good", "bad"])
    plan = cluster_plan(cars(), names, grow=["bad"], grow_by=0.10)
    assert outcome(cars(), plan, Market(), ASSUME)["new_profit"] < 0
    assert not is_protected(cars(), plan, Market(), ASSUME)


def test_a_stopped_cluster_does_not_grow():
    names = pd.Series(["good", "bad"])
    plan = cluster_plan(cars(), names, stop=["bad"], grow=["bad"], grow_by=0.5)
    assert not plan.new_share.any()


def test_simulated_growth_matches_the_expected_result(monkeypatch):
    df = cars(1000)
    names = pd.Series(["good", "bad"] * 1000)
    monkeypatch.setattr(
        scenarios, "predict", lambda model, rows: pd.Series(0.5, rows.index)
    )
    severity = SimpleNamespace(scale=0.5, predict=lambda rows: rows["expected"] / 0.5)
    models = SimpleNamespace(frequency=None, share=1.0, severity=severity)
    plans = {
        "nothing": cluster_plan(df, names),
        "grow": cluster_plan(df, names, grow=["good"], grow_by=0.5),
    }
    years = simulate(df, plans, models, Market(), ASSUME, years=4000)
    gain = (years["grow"] - years["nothing"]).mean()
    expected = outcome(df, plans["grow"], Market(), ASSUME)["new_profit"]
    assert gain == pytest.approx(expected, rel=0.10)
