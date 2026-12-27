from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from coral_bay.risk import scenarios
from coral_bay.risk.portfolio import Assumptions
from coral_bay.risk.scenarios import (
    Market,
    best_plan,
    compare,
    make_plan,
    outcome,
    simulate,
    standard_plans,
)

ASSUME = Assumptions(expenses=0.25, profit=0.05)


def cars(n=1):
    """A good car (loss ratio 0.5) and a bad one (1.4), both paying 100, n times over."""
    df = pd.DataFrame(
        {"exposure": 1.0, "premium": 100.0, "expected": [50.0, 140.0] * n}
    )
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
    assert table.loc["Walk-away price", "profit"] == pytest.approx(25 + 10)


def test_walk_away_price_is_never_worse_than_removing():
    """The key promise: if nobody accepts we are where removing would have left us."""
    plans = standard_plans(cars())
    for share in (0.0, 0.3, 0.7, 1.0):
        table = compare(cars(), plans, Market(accept_10=share), ASSUME)
        profit = table.set_index("plan")["profit"]
        assert profit["Walk-away price"] >= profit["Remove loss-making cars"] - 1e-9
        assert profit["Remove loss-making cars"] > profit["Do nothing"]


def test_the_promise_can_break_when_only_costly_drivers_accept():
    plans = standard_plans(cars())
    market = Market(accept_10=1.0, adverse=0.20)
    profit = compare(cars(), plans, market, ASSUME).set_index("plan")["profit"]
    assert profit["Walk-away price"] < profit["Remove loss-making cars"]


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
