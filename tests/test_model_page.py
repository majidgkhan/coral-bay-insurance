"""The Model results page, and the calculations behind it."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
from test_warehouse import write_tiny_raw

import coral_bay.risk.frequency
import coral_bay.risk.history
import coral_bay.risk.severity
from coral_bay.risk import boosting
from coral_bay.risk.boosting import model_summary, worst_groups
from coral_bay.risk.frequency import add_bands, add_risk_group
from coral_bay.risk.history import cause_rates, risk_group_history, summarise
from coral_bay.warehouse.build import build

PAGE = str(Path(__file__).parent.parent / "pages" / "2_Model_results.py")


def made_up_table(n=12_000):
    """Three years of drivers where the risk group claims four times as often."""
    rng = np.random.default_rng(3)
    df = pd.DataFrame(
        {
            "year": rng.choice([2024, 2025, 2026], n),
            "driver_age": rng.choice([22, 45], n),
            "sum_insured": rng.choice([150_000.0, 350_000.0], n),
            "region": rng.choice(["Arima", "Chaguanas"], n),
            "usage": rng.choice(["private", "commercial"], n),
            "exposure": rng.uniform(0.2, 1.0, n),
        }
    )
    df["gender"] = rng.choice(["F", "M"], n)
    df["marital_status"] = rng.choice(["single", "married"], n)
    df["income_band"] = rng.choice(["under 5k", "35k plus"], n)
    df["occupation"] = rng.choice(["clerical", "student"], n)
    df = add_risk_group(add_bands(df))
    rate = np.where(df["risk_group"] == 1, 0.8, 0.2)
    return df.assign(claims=rng.poisson(rate * df["exposure"]))


@pytest.fixture
def tiny_warehouse(tmp_path, monkeypatch):
    write_tiny_raw(tmp_path / "raw")
    build(tmp_path / "raw", tmp_path / "wh.duckdb")
    monkeypatch.setenv("CORAL_BAY_WAREHOUSE", str(tmp_path / "wh.duckdb"))
    st.cache_data.clear()  # never reuse another test's models
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


def test_page_shows_results_and_switches_model(tiny_warehouse, monkeypatch):
    table = made_up_table()
    vehicles = table.assign(premium=1_000.0, incurred=table["claims"] * 500.0)
    history = summarise(vehicles)
    claims = table.loc[table.index.repeat(table["claims"])]
    cost = np.random.default_rng(4).gamma(2.0, 250.0, len(claims))
    claims = claims.assign(incurred=cost, cause="collision")
    monkeypatch.setattr(coral_bay.risk.severity, "load_claims", lambda: claims)
    monkeypatch.setattr(coral_bay.risk.severity, "load_vehicles", lambda: vehicles)
    monkeypatch.setattr(coral_bay.risk.frequency, "load_table", lambda: table)
    monkeypatch.setattr(coral_bay.risk.history, "risk_group_history", lambda: history)
    monkeypatch.setattr(boosting, "GRID", boosting.GRID[:1])

    app = AppTest.from_file(PAGE).run(timeout=60)
    assert not app.exception
    assert not app.error
    actual = table.query("year == 2026 and risk_group == 1")["claims"].sum()
    assert app.metric[0].value == f"{actual:,}"
    headings = [s.value for s in app.subheader]
    assert "Severity model: how much does a claim cost?" in headings
    assert "Does the price cover the claims?" in headings
    assert "What kind of claims do they have?" in " ".join(
        m.value for m in app.markdown
    )
    assert any("times** what it is now" in m.value for m in app.markdown)

    app.segmented_control(key="lift_model").set_value("LightGBM").run(timeout=60)
    assert not app.exception


def test_page_explains_when_years_are_missing(tiny_warehouse):
    app = AppTest.from_file(PAGE).run(timeout=30)
    assert not app.exception
    assert "2024, 2025 and 2026" in app.warning[0].value


def test_page_explains_a_missing_warehouse(tmp_path, monkeypatch):
    monkeypatch.setenv("CORAL_BAY_WAREHOUSE", str(tmp_path / "missing.duckdb"))
    app = AppTest.from_file(PAGE).run(timeout=30)
    assert "No warehouse found" in app.error[0].value


def test_history_query_runs_on_a_real_warehouse(tiny_warehouse):
    out = risk_group_history()
    assert set(out["risk_group"]) == {0}  # the only customer is not in the group
    assert (out["loss_ratio"] >= 0).all()


def test_history_keeps_the_group_apart():
    rows = pd.DataFrame(
        {
            "year": [2026, 2026],
            "driver_age": [22, 45],
            "sum_insured": [350_000.0, 350_000.0],
            "region": ["Chaguanas", "Chaguanas"],
            "exposure": [0.5, 1.0],
            "premium": [100.0, 200.0],
            "claims": [1, 0],
            "incurred": [150.0, 0.0],
        }
    )
    out = summarise(rows).set_index("risk_group")
    assert out.loc[1, "loss_ratio"] == 1.5
    assert out.loc[1, "claims_per_100"] == 200
    assert out.loc[0, "loss_ratio"] == 0


def test_cause_rates_compare_only_similar_drivers():
    people = {
        "driver_age": [22, 22, 45],
        "sum_insured": [350_000.0] * 3,
        "region": ["Chaguanas", "Arima", "Chaguanas"],
    }
    vehicles = add_risk_group(pd.DataFrame({**people, "exposure": [2.0, 4.0, 9.0]}))
    claims = add_risk_group(
        pd.DataFrame({**people, "cause": ["collision", "collision", "theft"]})
    )
    rates = cause_rates(claims, vehicles)
    assert list(rates["cause"]) == ["collision"]  # the 45-year-old's theft is left out
    assert rates.loc[0, "risk_group"] == 50
    assert rates.loc[0, "similar_drivers"] == 25


def test_summary_and_worst_groups():
    test = made_up_table()
    expected = pd.DataFrame(
        {"Same rate for everyone": 1.0, "GLM": test["claims"] + 0.1}, index=test.index
    )
    summary = model_summary(test, expected).set_index("model")
    assert summary.loc["GLM", "error"] < summary.loc["Same rate for everyone", "error"]
    assert summary.loc["Same rate for everyone", "risk_group_claims"] == pytest.approx(
        test["risk_group"].sum()
    )
    worst = worst_groups(test, expected)
    assert "Same rate for everyone" not in worst
    assert (worst["GLM"] < 1).all()
