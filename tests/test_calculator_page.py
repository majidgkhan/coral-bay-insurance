"""The Price calculator page, and the estimate behind it."""

from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest
from test_model_page import made_up_table, tiny_warehouse  # noqa: F401 (a fixture)

import coral_bay.risk.severity
from coral_bay.risk.severity import estimate, expected_cost, fit_models

PAGE = str(Path(__file__).parent.parent / "pages" / "3_Price_calculator.py")


@pytest.fixture(scope="module")
def data():
    vehicles = made_up_table()
    claims = vehicles.loc[vehicles.index.repeat(vehicles["claims"])]
    cost = np.random.default_rng(4).gamma(2.0, 0.05 * claims["sum_insured"])
    return claims.assign(incurred=cost), vehicles


def test_estimate_matches_the_model_used_for_everyone(data):
    claims, vehicles = data
    models = fit_models(claims, vehicles)
    row = vehicles.iloc[[0]].assign(exposure=1.0)
    details = row[["driver_age", "sum_insured", "region", "usage"]].iloc[0]
    one = estimate(models, **details)
    assert one["pure_premium"] == pytest.approx(expected_cost(row, *models).iloc[0])
    product = one["claims_per_year"] * one["cost_per_claim"]
    assert product == pytest.approx(one["pure_premium"])


def test_risk_group_costs_more_and_ends_at_25(data):
    models = fit_models(*data)
    young = estimate(models, 24, 350_000, "Chaguanas", "private")
    older = estimate(models, 45, 350_000, "Chaguanas", "private")
    assert young["risk_group"]
    assert not older["risk_group"]
    assert young["pure_premium"] > 2 * older["pure_premium"]


def test_page_updates_when_the_driver_changes(data, tiny_warehouse, monkeypatch):  # noqa: F811
    claims, vehicles = data
    monkeypatch.setattr(coral_bay.risk.severity, "load_claims", lambda: claims)
    monkeypatch.setattr(coral_bay.risk.severity, "load_vehicles", lambda: vehicles)

    app = AppTest.from_file(PAGE).run(timeout=30)
    assert not app.exception
    app.selectbox(key="region").set_value("Chaguanas").run(timeout=30)
    assert "risk group" in app.warning[0].value
    young = float(app.metric[0].value.replace(",", ""))

    app.slider(key="age").set_value(45).run(timeout=30)
    assert not app.exception
    assert not app.warning
    assert float(app.metric[0].value.replace(",", "")) < young / 2


def test_page_explains_when_there_are_too_few_claims(tiny_warehouse):  # noqa: F811
    app = AppTest.from_file(PAGE).run(timeout=30)
    assert not app.exception
    assert "need more motor claims" in app.warning[0].value


def test_page_explains_a_missing_warehouse(tmp_path, monkeypatch):
    monkeypatch.setenv("CORAL_BAY_WAREHOUSE", str(tmp_path / "missing.duckdb"))
    app = AppTest.from_file(PAGE).run(timeout=30)
    assert "No warehouse found" in app.error[0].value
