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


def test_default_plan_is_protected_and_beats_today(app):
    today, plan, nobody = (number(m) for m in app.metric[:3])
    assert plan > today
    assert nobody > today
    assert "Protected" in app.success[0].value


def test_raising_everyone_is_not_protected(app):
    app.segmented_control(key="who").set_value("Nobody")
    app.slider(key="everyone").set_value(10).run(timeout=60)
    assert not app.exception
    assert "Not protected" in app.warning[0].value


def test_doing_nothing_changes_no_prices(app):
    app.segmented_control(key="who").set_value("Nobody").run(timeout=60)
    assert not app.exception
    assert app.metric[0].value == app.metric[1].value
    assert "**0 cars**" in " ".join(m.value for m in app.markdown)


def test_simulation_runs(app):
    before = len(app.dataframe)
    app.button(key="simulate").click().run(timeout=60)
    assert not app.exception
    assert len(app.dataframe) == before + 1
    assert "Out of 1,000 imagined years" in " ".join(m.value for m in app.markdown)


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
    app.run(timeout=60)
    assert "For **1** of them" in " ".join(m.value for m in app.markdown)
    app.toggle(key="only_other").set_value(True).run(timeout=60)
    assert not app.exception
    assert list(app.dataframe[-1].value["other_policies"]) == ["home"]
