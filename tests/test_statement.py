"""The underwriting statement and the profit bridge, checked by hand."""

import numpy as np
import pandas as pd
import pytest

from coral_bay.risk.portfolio import Assumptions
from coral_bay.risk.scenarios import Market, Plan, outcome
from coral_bay.risk.statement import actual, bridge, expected

ASSUME = Assumptions(expenses=0.25, profit=0.05)
CARS = pd.DataFrame(
    {"exposure": 1.0, "premium": [100.0, 100.0], "expected": [50.0, 140.0]}
)
STOP_BAD = Plan(np.zeros(2), np.array([False, True]))
RAISE_BAD = Plan(np.array([0.0, 0.5]), np.zeros(2, bool))


def test_actual_statement_by_hand():
    rows = CARS.assign(year=2026, incurred=[0.0, 120.0])
    out = actual(rows, 2026, Market(fixed_share=0.4), ASSUME)
    assert out["Claims incurred"] == -120
    assert out["Fixed expenses"] == pytest.approx(-20)
    assert out["Variable expenses"] == pytest.approx(-30)
    assert out["Underwriting result"] == pytest.approx(30)
    assert out["Combined ratio"] == pytest.approx(0.85)


def test_fixed_expenses_stay_when_a_cluster_is_stopped():
    out = expected(CARS, STOP_BAD, Market(fixed_share=0.4), ASSUME)
    assert out["Cars insured"] == 1
    assert out["Fixed expenses"] == pytest.approx(-20)
    assert out["Underwriting result"] == pytest.approx(100 - 50 - 20 - 15)


GROW_GOOD = Plan(np.array([0.0, 0.5]), np.zeros(2, bool), np.array([0.2, 0.0]))


@pytest.mark.parametrize("plan", [STOP_BAD, RAISE_BAD, GROW_GOOD])
def test_statement_and_bridge_agree_with_the_scenario(plan):
    market = Market(adverse=0.1, claims_shock=0.05, fixed_share=0.3)
    profit = outcome(CARS, plan, market, ASSUME)["profit"]
    assert expected(CARS, plan, market, ASSUME)["Underwriting result"] == pytest.approx(
        profit
    )
    steps = bridge(CARS, plan, market, ASSUME)
    assert steps["amount"][:-1].sum() == pytest.approx(profit)
    assert steps["amount"].iloc[-1] == pytest.approx(profit)
    assert (steps["high"] - steps["low"]).to_numpy() == pytest.approx(
        steps["amount"].abs().to_numpy()
    )


def test_growth_has_its_own_step_and_cost_line():
    out = expected(CARS, GROW_GOOD, Market(accept_10=1.0, win_cost=0.2), ASSUME)
    assert out["Cost of winning customers"] == pytest.approx(-0.2 * 20)
    assert out["Cars insured"] == pytest.approx(2.2)
    assert "New customers" in set(bridge(CARS, GROW_GOOD, Market(), ASSUME)["step"])
    assert "New customers" not in set(bridge(CARS, STOP_BAD, Market(), ASSUME)["step"])
