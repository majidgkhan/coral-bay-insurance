"""The Portfolio optimiser page."""

from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest
from test_model_page import made_up_table, tiny_warehouse  # noqa: F401 (a fixture)

import coral_bay.risk.scenarios
import coral_bay.risk.severity

PAGE = str(Path(__file__).parent.parent / "pages" / "4_Portfolio_optimiser.py")


@pytest.fixture
def app(tiny_warehouse, monkeypatch):  # noqa: F811
    df = made_up_table()
    ids = [f"PO{i}" for i in range(len(df))]
    df = df.assign(policy_id=ids, vehicle_id=ids, status="active")
    df["premium"] = 0.05 * df["sum_insured"] * df["exposure"]
    claims = df.loc[df.index.repeat(df["claims"])].reset_index(names="row")
    claims["incurred"] = np.random.default_rng(4).gamma(
        4.0, 0.03 * claims["sum_insured"]
    )
    cost = claims.groupby("row")["incurred"].sum()
    df["incurred"] = cost.reindex(df.index, fill_value=0.0)
    monkeypatch.setattr(coral_bay.risk.severity, "load_claims", lambda: claims)
    monkeypatch.setattr(coral_bay.risk.severity, "load_vehicles", lambda: df)
    page = AppTest.from_file(PAGE).run(timeout=60)
    assert not page.exception
    return page


def number(metric) -> float:
    return float(metric.value.replace(",", ""))


def text(app) -> str:
    return " ".join(m.value for m in app.markdown)


def open_tab(app, name):
    app.session_state["view"] = name
    app.run(timeout=60)
    assert not app.exception


def test_default_plan_is_protected_and_beats_today(app):
    today, plan, nobody = (number(m) for m in app.metric[:3])
    assert app.multiselect(key="walk_Region").value == ["Risk group"]
    assert plan > today
    assert nobody > today
    assert len(app.success) == 1


def test_raising_everyone_is_not_protected(app):
    app.multiselect(key="walk_Region").set_value([])
    app.slider(key="everyone").set_value(10).run(timeout=60)
    assert not app.exception
    assert len(app.warning) == 1


def test_choosing_no_clusters_changes_nothing(app):
    app.multiselect(key="walk_Region").set_value([]).run(timeout=60)
    assert app.metric[0].value == app.metric[1].value
    assert not app.success
    assert not app.warning
    open_tab(app, "Action list")
    assert "**0 cars**" in text(app)


def test_stopping_a_cluster_removes_its_customers(app):
    app.multiselect(key="walk_Region").set_value([])
    app.multiselect(key="stop_Region").set_value(["Arima"]).run(timeout=60)
    assert not app.exception
    assert number(app.metric[3]) < 60
    open_tab(app, "Action list")
    listed = app.dataframe[-1].value
    assert set(listed["region"]) == {"Arima"}
    assert set(listed["action"]) == {"Do not renew"}


@pytest.mark.parametrize("by", ["Age and car value", "Vehicle use"])
def test_other_ways_to_group(app, by):
    before = app.metric[1].value
    app.segmented_control(key="by").set_value(by).run(timeout=60)
    assert not app.exception
    assert app.metric[1].value == before  # the default plan is the same customers


def test_statement_matches_the_headline(app):
    today, plan = app.metric[0].value, app.metric[1].value
    open_tab(app, "Financial statement")
    result = app.table[0].value.loc["**Underwriting result**"]
    bracket = lambda x: f"**({x[1:]})**" if x.startswith("-") else f"**{x}**"
    assert result["No change (expected)"] == bracket(today)
    assert result["Your plan (expected)"] == bracket(plan)


def test_simulation_runs(app):
    open_tab(app, "Risk")
    assert "Out of 1,000 imagined years" in text(app)


def test_page_explains_when_there_are_too_few_claims(tiny_warehouse):  # noqa: F811
    page = AppTest.from_file(PAGE).run(timeout=30)
    assert not page.exception
    assert "models need motor claims" in page.warning[0].value


def test_action_list_shows_other_policies(tiny_warehouse, app, monkeypatch):  # noqa: F811
    monkeypatch.setattr(
        coral_bay.risk.scenarios,
        "add_other_policies",
        lambda a: a.assign(other_policies=["home"] + ["none"] * (len(a) - 1)),
    )
    open_tab(app, "Action list")
    assert "For **1** of them" in text(app)
    app.toggle(key="only_other").set_value(True).run(timeout=60)
    assert not app.exception
    assert list(app.dataframe[-1].value["other_policies"]) == ["home"]
