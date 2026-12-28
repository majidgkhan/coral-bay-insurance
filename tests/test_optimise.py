"""The optimiser: is its answer really the best one, and does it obey the limits?"""

import numpy as np
import pandas as pd
import pytest

from coral_bay.risk.optimise import (
    SMALLEST,
    Goal,
    best_prices,
    highest_increase,
    trade_off,
    who_pays_more,
)
from coral_bay.risk.portfolio import Assumptions, set_prices
from coral_bay.risk.scenarios import Market, Plan, outcome

ASSUME = Assumptions(0.25, 0.05)
FREE = Goal(keep=0.0, good=0.10)


def book(n=400, seed=1):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "exposure": rng.uniform(0.2, 1, n),
            "driver_age": rng.integers(18, 70, n),
            "sum_insured": rng.uniform(5e4, 5e5, n),
            "region": rng.choice(["Arima", "Chaguanas"], n),
            "usage": "private",
        }
    )
    df["premium"] = df["exposure"] * rng.uniform(2000, 9000, n)
    df["expected"] = df["premium"] * rng.gamma(6, 0.11, n)
    df["incurred"] = df["expected"]
    df["risk_group"] = (df["expected"] > 1.1 * df["premium"]).astype(int)
    return set_prices(df, ASSUME)


def profit(cars, change, market):
    plan = Plan(change, np.zeros(len(cars), bool))
    return outcome(cars, plan, market, ASSUME)["profit"]


@pytest.mark.parametrize(
    "market",
    [
        Market(0.95),
        Market(0.7),
        Market(0.9, adverse=0.2, claims_shock=0.1, fixed_share=0.4),
        Market(0.0),
        Market(1.0),
    ],
)
def test_no_other_price_beats_the_answer_for_any_car(market):
    """Checks the formula against trying 200 prices for every car."""
    cars = book(60)
    found = best_prices(cars, FREE, market, ASSUME).change
    highest = highest_increase(cars, FREE)
    for i in range(len(cars)):
        one = cars.iloc[[i]]
        tries = np.linspace(0, highest[i], 200)
        tries = tries[(tries == 0) | (tries >= SMALLEST)]
        best = max(profit(one, np.array([t]), market) for t in tries)
        assert profit(one, found[[i]], market) >= best - 1e-6 * abs(best) - 1e-6


@pytest.mark.parametrize("keep", [0.85, 0.95, 0.99, 1.0])
def test_keeps_enough_customers_without_keeping_far_too_many(keep):
    cars, market = book(), Market(0.8)
    plan = best_prices(cars, Goal(keep, good=0.10), market, ASSUME)
    kept = outcome(cars, plan, market, ASSUME)["customers_kept"]
    assert keep - 1e-9 <= kept <= keep + 0.005


def test_beats_random_plans_that_keep_as_many_customers():
    cars, market = book(), Market(0.85)
    goal = Goal(0.93, good=0.10)
    best = outcome(cars, best_prices(cars, goal, market, ASSUME), market, ASSUME)
    highest, rng = highest_increase(cars, goal), np.random.default_rng(2)
    tried = 0
    for _ in range(3000):
        change = highest * (rng.random(len(cars)) < rng.random()) * rng.random()
        result = outcome(cars, Plan(change, change < 0), market, ASSUME)
        if result["customers_kept"] >= goal.keep:
            tried += 1
            assert result["profit"] < best["profit"]
    assert tried > 200


def test_good_customers_are_left_alone_unless_allowed():
    cars, market = book(), Market(0.95)
    good = (cars["expected_profit"] >= 0).to_numpy()
    assert not best_prices(cars, Goal(0.0), market, ASSUME).change[good].any()
    allowed = best_prices(cars, FREE, market, ASSUME).change[good]
    assert 0 < allowed.max() <= 0.10


def test_nobody_pays_more_than_the_limits():
    cars = book()
    change = best_prices(cars, Goal(0.0, largest=0.25), Market(0.95), ASSUME).change
    assert change.max() == pytest.approx(0.25)
    free = best_prices(cars, Goal(0.0), Market(0.95), ASSUME).change
    fair = cars["walk_away_price"] / cars["premium"] - 1
    assert (free <= np.maximum(fair, 0) + 1e-9).all()


def test_keeping_more_customers_never_adds_profit():
    shares = [0.8, 0.9, 0.95, 1.0]
    curve = trade_off(book(), FREE, Market(0.8), Market(0.5), ASSUME, shares)
    assert (np.diff(curve["profit"]) <= 1e-6).all()
    assert (curve["kept_if_worse"] <= curve["kept"]).all()
    assert (curve["kept"] >= curve["keep"] - 1e-9).all()


def test_groups_cover_every_car_and_say_who_pays_more():
    cars = book()
    plan = best_prices(cars, Goal(0.0), Market(0.95), ASSUME)
    table = who_pays_more(cars, plan, Market(0.95), ASSUME)
    assert table["cars"].sum() == pytest.approx(cars["exposure"].sum())
    assert (table["change"] * table["price_now"] * table["cars"]).sum() == (
        pytest.approx((cars["premium"] * plan.change).sum())
    )
    good = table[table["who"] == "Good customers"]
    assert not good["raised"].any()
    assert table["who"].iloc[0] == "Risk group"
    assert (table.loc[table["raised"], "expected_claims"] > 75).all()


def test_an_empty_book_has_an_empty_plan():
    assert len(best_prices(book().head(0), Goal(), Market(), ASSUME).change) == 0
