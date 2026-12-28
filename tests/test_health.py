"""The model health check: quiet when all is well, loud when something breaks."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from test_model_page import made_up_table, tiny_warehouse  # noqa: F401 (a fixture)

import coral_bay.risk.severity
from coral_bay.risk.health import (
    ACT,
    OK,
    WATCH,
    health_check,
    judge,
    overall,
    stability,
)

PAGE = str(Path(__file__).parent.parent / "pages" / "6_Model_health.py")


def made_up_claims(vehicles, seed=4):
    claims = vehicles.loc[vehicles.index.repeat(vehicles["claims"])]
    claims = claims.reset_index(names="row").assign(status="paid")
    rng = np.random.default_rng(seed)
    claims["incurred"] = rng.gamma(4.0, 0.03 * claims["sum_insured"])
    cost = claims.groupby("row")["incurred"].sum()
    return claims, vehicles.assign(incurred=cost.reindex(vehicles.index, fill_value=0))


@pytest.fixture(scope="module")
def healthy():
    return made_up_claims(made_up_table(40_000))


def status(checks, name):
    return checks.set_index("check").loc[name, "status"]


def test_a_healthy_model_raises_no_alarm(healthy):
    checks = health_check(*healthy)
    assert overall(checks) == OK, checks


def test_dearer_claims_raise_the_alarm(healthy):
    claims, vehicles = (df.copy() for df in healthy)
    for df in (claims, vehicles):
        df.loc[df["year"] == 2026, "incurred"] *= 1.3
    checks = health_check(claims, vehicles)
    assert status(checks, "Cost of claims") == ACT
    assert status(checks, "Number of claims") == OK
    assert overall(checks) == ACT


def test_new_kinds_of_customer_are_noticed(healthy):
    claims, vehicles = healthy
    old = (vehicles["year"] == 2026) & (vehicles["driver_age"] == 45)
    keep = ~old | (np.arange(len(vehicles)) % 5 == 0)
    checks = health_check(claims, vehicles[keep])
    assert status(checks, "Customer mix: driver age") == ACT
    assert status(checks, "Customer mix: risk group") == WATCH
    assert status(checks, "Customer mix: region") == OK


def test_open_claims_are_noticed(healthy):
    claims, vehicles = healthy
    now = claims["year"] == 2026
    claims = claims.assign(
        status=np.where(now & (claims.index % 5 == 0), "open", "paid")
    )
    assert status(health_check(claims, vehicles), "Claims still open") == WATCH


@pytest.mark.parametrize(
    "actual, luck, expected",
    [
        (104, 0.1, OK),  # certain, but small
        (107, 1, WATCH),
        (115, 6.5, WATCH),  # big, but not enough proof to act
        (120, 1, ACT),
        (80, 1, ACT),  # too low is wrong too
        (120, 15, OK),  # big, but could be luck
    ],
)
def test_a_gap_must_be_big_and_not_luck(actual, luck, expected):
    assert judge(actual, 100, luck) == expected


def test_stability_by_hand():
    before = pd.Series({"a": 50.0, "b": 50.0})
    assert stability(before, before * 3) == pytest.approx(0)
    now = pd.Series({"a": 80.0, "b": 20.0})
    assert stability(before, now) == pytest.approx(
        0.3 * np.log(1.6) - 0.3 * np.log(0.4)
    )
    assert stability(before, pd.Series({"a": 50.0, "c": 50.0})) > 1


def test_page_shows_the_verdict_and_the_card(tiny_warehouse, monkeypatch, healthy):  # noqa: F811
    claims, vehicles = healthy
    monkeypatch.setattr(coral_bay.risk.severity, "load_claims", lambda: claims)
    monkeypatch.setattr(coral_bay.risk.severity, "load_vehicles", lambda: vehicles)
    page = AppTest.from_file(PAGE).run(timeout=60)
    assert not page.exception
    assert page.success[0].title == "The models are healthy"
    assert "What it is for" in page.expander[0].markdown[0].value


def test_page_explains_when_there_are_too_few_claims(tiny_warehouse):  # noqa: F811
    page = AppTest.from_file(PAGE).run(timeout=30)
    assert not page.exception
    assert "models need motor claims" in page.warning[0].value
