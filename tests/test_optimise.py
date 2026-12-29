"""The optimiser: is its answer really the best one, and does it obey the limits?"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from coral_bay.risk.optimise import (
    SMALLEST,
    Goal,
    bad_year_average,
    balanced_mix,
    best_prices,
    chance_mix,
    highest_increase,
    list_choices,
    mix_to_plan,
    robust_mix,
    safest_prices,
    trade_off,
    who_pays_more,
)
from coral_bay.risk.portfolio import Assumptions, set_prices
from coral_bay.risk.scenarios import Doubt, Market, Plan, outcome, simulate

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


def test_bad_year_average_by_hand():
    assert bad_year_average(np.arange(100.0)) == pytest.approx(2)  # 0, 1, 2, 3 and 4


class Rate:
    """A stand-in for the models: every car has the same chance of a claim."""

    scale = 1.0

    def __init__(self, value):
        self.value = value

    def predict(self, cars, offset=None):
        return pd.Series(np.broadcast_to(self.value, len(cars)), cars.index)


def models_for(cars):
    return SimpleNamespace(
        frequency=Rate(0.2), severity=Rate(cars["expected"] / 0.2), share=1.0
    )


@pytest.mark.parametrize("keep", [0.90, 0.97])
def test_the_safest_plan_has_better_bad_years_and_obeys_the_limits(keep):
    cars, market, goal = book(), Market(0.9), Goal(keep, good=0.10)
    models = models_for(cars)
    safe = safest_prices(cars, goal, models, market, ASSUME, years=300)
    kept = outcome(cars, safe, market, ASSUME)["customers_kept"]
    assert kept >= keep - 1e-9
    assert (safe.change <= highest_increase(cars, goal) + 1e-9).all()
    good = (cars["expected_profit"] >= 0).to_numpy()
    assert not safe.removed[good].any()
    nothing = Plan(np.zeros(len(cars)), np.zeros(len(cars), bool))
    plans = {"nothing": nothing, "safe": safe}
    # judged on years it has not seen
    years = simulate(cars, plans, models, market, ASSUME, years=600, doubt=Doubt())
    assert bad_year_average(years["safe"].to_numpy()) > bad_year_average(
        years["nothing"].to_numpy()
    )


def test_the_safest_plan_can_be_to_do_nothing():
    cars = book()
    cars = cars[cars["expected_profit"] > 0]
    plan = safest_prices(cars, Goal(), models_for(cars), Market(), ASSUME, years=50)
    assert not plan.change.any()
    assert not plan.removed.any()


@pytest.fixture(scope="module")
def planned():
    cars, goal = book(), Goal(0.90, good=0.10)
    choices = list_choices(cars, goal, models_for(cars), Market(0.9), ASSUME, years=300)
    return cars, goal, choices


def test_more_safety_means_a_lower_average_and_better_bad_years(planned):
    """Along the frontier the average year falls and the worst years improve."""
    _, goal, choices = planned
    years = [
        choices.profit @ balanced_mix(choices, goal.keep, s) for s in (0, 0.3, 0.6, 1)
    ]
    average = [y.mean() for y in years]
    bad = [bad_year_average(y) for y in years]
    assert all(np.diff(average) <= 1e-6)
    assert all(np.diff(bad) >= -1e-6)


def test_robust_has_the_best_worst_case(planned):
    _, goal, choices = planned
    robust = (choices.worst_cases @ robust_mix(choices, goal.keep)).min()
    for safety in (0, 0.5, 1):
        mix = balanced_mix(choices, goal.keep, safety)
        assert robust >= (choices.worst_cases @ mix).min() - 1e-6


def test_the_chance_limit_is_met_or_admitted(planned):
    _, goal, choices = planned
    mix, possible = chance_mix(choices, goal.keep, 0.0)
    boldest = balanced_mix(choices, goal.keep, 0.0)
    assert possible
    assert (choices.profit @ mix).mean() == pytest.approx(
        (choices.profit @ boldest).mean()
    )
    assert not chance_mix(choices, goal.keep, 1.01)[1]


def test_every_mix_becomes_a_plan_that_obeys_the_limits(planned):
    cars, goal, choices = planned
    good = (cars["expected_profit"] >= 0).to_numpy()
    for mix in (balanced_mix(choices, 0.9, 0), robust_mix(choices, 0.9)):
        plan = mix_to_plan(cars, choices, mix, goal, Market(0.9))
        assert outcome(cars, plan, Market(0.9), ASSUME)["customers_kept"] >= 0.9 - 1e-9
        assert (plan.change <= highest_increase(cars, goal) + 1e-9).all()
        assert not plan.removed[good].any()


def test_customers_worth_more_elsewhere_get_smaller_increases():
    cars, goal = book(), Goal(0.0, good=0.10)
    plain = best_prices(cars, goal, Market(0.9), ASSUME)
    valued = best_prices(cars, goal, Market(0.9), ASSUME, other=1e6)
    assert plain.change.any()
    assert (valued.change <= plain.change + 1e-9).all()
    assert valued.change.sum() < plain.change.sum()
