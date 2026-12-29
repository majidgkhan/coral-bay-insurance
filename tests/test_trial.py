"""The trial planner: are its promises about luck and size true?"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from streamlit.testing.v1 import AppTest
from test_model_page import made_up_table, tiny_warehouse  # noqa: F401 (a fixture)

import coral_bay.risk.severity
import coral_bay.risk.trial
from coral_bay.risk.portfolio import Assumptions
from coral_bay.risk.trial import (
    NAMES,
    Book,
    assign_groups,
    balance,
    chance_of_noticing,
    chance_of_noticing_claims,
    customers_needed,
    extra_claims_allowed,
    next_to_renew,
    one_page,
    trial_effect,
)

ASSUME = Assumptions(0.25, 0.05)
BOOK = Book(15_000, 9_000.0, 0.62, 0.80, 1.3, 0.17)


def noticed(rng, a, b, each, rounds=20_000):
    """How often a real trial of this size would call the difference real."""
    x, y = rng.binomial(each, a, rounds) / each, rng.binomial(each, b, rounds) / each
    pooled = (x + y) / 2
    noise = np.sqrt(2 * pooled * (1 - pooled) / each)
    return (np.abs(x - y) / noise > norm.ppf(0.975)).mean()


@pytest.mark.parametrize("drop", [0.03, 0.05, 0.10])
def test_the_size_keeps_both_promises_in_simulated_trials(drop):
    rng = np.random.default_rng(1)
    each = customers_needed(0.80, drop)
    assert noticed(rng, 0.80, 0.80 - drop, each) == pytest.approx(0.80, abs=0.02)
    assert noticed(rng, 0.80, 0.80, each) == pytest.approx(0.05, abs=0.01)
    assert chance_of_noticing(each, 0.80, drop) == pytest.approx(0.80, abs=0.01)


def test_chance_of_noticing_claims_in_simulated_trials():
    rng, cars, rate = np.random.default_rng(2), 8_000, 0.17
    a, b = (rng.poisson(cars * rate * x, 20_000) for x in (1.0, 1.1))
    seen = np.abs(np.log(b / a)) / np.sqrt(1 / a + 1 / b) > norm.ppf(0.975)
    told = chance_of_noticing_claims(cars, rate, 0.10)
    assert seen.mean() == pytest.approx(told, abs=0.02)


def test_smaller_changes_need_more_customers():
    sizes = [customers_needed(0.8, d) for d in (0.02, 0.04, 0.08)]
    assert sizes == sorted(sizes, reverse=True)


@pytest.mark.parametrize("rise, drop", [(0.10, 0.0), (0.10, 0.08), (0.05, 0.02)])
def test_extra_claims_allowed_is_exactly_break_even(rise, drop):
    extra = extra_claims_allowed(rise, drop, BOOK, ASSUME)
    before = 0.80 * (0.75 - 0.62)
    after = (0.80 - drop) * (0.75 * (1 + rise) - 0.62 * (1 + extra))
    assert after == pytest.approx(before)


def test_trial_effect_by_hand():
    book = replace(BOOK, renewal=1.0, price=100.0)
    # 10 customers a group, nobody leaves: 75 cents of each extra dollar is ours
    assert trial_effect(10, 1.0, 0.0, book, ASSUME) == pytest.approx(
        10 * 0.75 * (5 + 10)
    )
    assert trial_effect(10, 0.7, 0.2, book, ASSUME) < 0


def people(n=900):
    rng = np.random.default_rng(3)
    days = pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    return pd.DataFrame(
        {
            "policy_id": [f"P{i}" for i in range(n)],
            "region": rng.choice(["Arima", "Couva"], n),
            "cars": 1.0,
            "price": rng.gamma(2, 4000, n),
            "end_date": pd.Timestamp("2027-01-01") + days,
        }
    ).assign(expected=lambda d: 0.6 * d["price"])


def test_groups_are_equal_alike_and_repeatable():
    groups = assign_groups(people(600))
    table = balance(groups)
    assert list(table["customers"]) == [200] * 3
    assert groups["policy_id"].is_unique
    assert table["price"].max() / table["price"].min() < 1.03
    rise = (groups["new_price"] / groups["price"] - 1).round(6)
    assert rise.groupby(groups["group"]).unique().str[0].to_dict() == dict(
        zip(NAMES, (0.0, 0.05, 0.10), strict=True)
    )
    assert assign_groups(people(600)).equals(groups)
    assert not assign_groups(people(600), seed=2).equals(groups)


def test_the_first_renewals_after_the_start_month_join():
    march = pd.Period("2027-03", "M")
    chosen = next_to_renew(people(), march, 100)
    assert len(chosen) == 100
    assert chosen["end_date"].min() >= pd.Timestamp("2027-03-01")
    later = people()[lambda d: d["end_date"] > chosen["end_date"].max()]
    assert len(later) > 400


def test_there_may_be_too_few_customers():
    december = pd.Period("2027-12", "M")
    assert len(next_to_renew(people(), december, 800)) < 800
    assert len(assign_groups(people(100))) == 99
    assert assign_groups(people(0)).empty


def test_the_one_page_plan_has_the_numbers():
    page = one_page(BOOK, 0.04, 200, assign_groups(people(600)), ASSUME)
    assert "600 good customers" in page
    assert "from January 2027 to December 2027" in page
    assert "Legal" in page


# --- The page ---
PAGE = str(Path(__file__).parent.parent / "pages" / "7_Plan_a_trial.py")


@pytest.fixture
def app(tiny_warehouse, monkeypatch):  # noqa: F811
    df = made_up_table(36_000)
    ids = [f"PO{i}" for i in range(len(df))]
    df = df.assign(policy_id=ids, vehicle_id=ids, status="active")
    df["premium"] = 0.05 * df["sum_insured"] * df["exposure"]
    claims = df.loc[df.index.repeat(df["claims"])].reset_index(names="row")
    claims["incurred"] = 0.10 * claims["sum_insured"]
    ends = pd.DataFrame({"policy_id": ids})
    ends["end_date"] = pd.date_range("2027-01-01", "2027-12-31", periods=len(ids))
    renewals = pd.DataFrame(
        {
            "year": [2025, 2026],
            "ended": [900, 900],
            "renewed": [0.8, 0.8],
            "price_change": [-0.1, 0.0],
        }
    )
    monkeypatch.setattr(coral_bay.risk.severity, "load_claims", lambda: claims)
    monkeypatch.setattr(coral_bay.risk.severity, "load_vehicles", lambda: df)
    monkeypatch.setattr(coral_bay.risk.trial, "load_end_dates", lambda: ends)
    monkeypatch.setattr(coral_bay.risk.trial, "load_renewals", lambda: renewals)
    page = AppTest.from_file(PAGE).run(timeout=60)
    assert not page.exception
    return page


def test_a_smaller_change_needs_a_bigger_trial(app):
    size = lambda: int(app.metric[0].value.replace(",", ""))
    before = size()
    app.slider(key="drop").set_value(8).run(timeout=60)
    assert not app.exception
    assert size() < before


def test_the_page_says_when_there_are_too_few_customers(app):
    app.slider(key="drop").set_value(2).run(timeout=60)
    assert not app.exception
    assert "Not enough customers" in [w.title for w in app.warning]


def test_page_explains_when_there_are_too_few_claims(tiny_warehouse):  # noqa: F811
    page = AppTest.from_file(PAGE).run(timeout=30)
    assert not page.exception
    assert "need motor claims" in page.warning[0].value
