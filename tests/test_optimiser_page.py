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
def simple(tiny_warehouse, monkeypatch):  # noqa: F811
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


@pytest.fixture
def app(simple):
    simple.segmented_control(key="mode").set_value("Detailed").run(timeout=60)
    assert not simple.exception
    return simple


def number(metric) -> float:
    return float(metric.value.replace(",", ""))


def text(app) -> str:
    return " ".join(m.value for m in app.markdown)


def titles(app) -> set[str]:
    return {box.title for box in [*app.success, *app.warning, *app.info]}


def open_tab(app, name):
    app.session_state["view"] = name
    app.run(timeout=60)
    assert not app.exception


def test_default_plan_is_protected_and_beats_today(app):
    today, plan, nobody = (number(m) for m in app.metric[:3])
    assert app.multiselect(key="walk_Region").value == ["Risk group"]
    assert plan > today
    assert nobody > today
    assert "Protected" in titles(app)


def test_raising_everyone_is_not_protected(app):
    app.multiselect(key="walk_Region").set_value([])
    app.slider(key="everyone").set_value(10).run(timeout=60)
    assert not app.exception
    assert "Not protected" in titles(app)


def test_choosing_no_clusters_changes_nothing(app):
    app.multiselect(key="walk_Region").set_value([]).run(timeout=60)
    assert app.metric[0].value == app.metric[1].value
    assert not {"Protected", "Not protected"} & titles(app)
    open_tab(app, "5. Take action")
    assert "**0 cars**" in text(app)


def test_stopping_a_cluster_removes_its_customers(app):
    app.multiselect(key="walk_Region").set_value([])
    app.multiselect(key="stop_Region").set_value(["Arima"]).run(timeout=60)
    assert not app.exception
    assert number(app.metric[3]) < 60
    open_tab(app, "5. Take action")
    listed = app.dataframe[-1].value
    assert set(listed["region"]) == {"Arima"}
    assert set(listed["action"]) == {"Do not renew"}


@pytest.mark.parametrize(
    "by", [["Age", "Car value"], ["Gender", "Marital status"], ["Likely wealthy"]]
)
def test_other_ways_to_group(app, by):
    before = app.metric[1].value
    app.pills(key="by").set_value(by).run(timeout=60)
    assert not app.exception
    assert app.metric[1].value == before  # the default plan is the same customers
    assert "Risk group" in app.selectbox[0].options


def test_pricing_by_gender_gives_a_legal_warning(app):
    app.pills(key="by").set_value(["Gender"]).run(timeout=60)
    assert "unless legal agrees" in " ".join(w.value for w in app.warning)


def test_at_most_three_details_and_never_none(app):
    app.pills(key="by").set_value(["Region", "Age", "Gender", "Income"])
    app.run(timeout=60)
    assert not app.exception
    assert "Three is the most" in app.warning[0].value
    app.pills(key="by").set_value([]).run(timeout=60)
    assert not app.exception
    assert app.multiselect(key="walk_Region").value == ["Risk group"]


def test_statement_matches_the_headline(app):
    today, plan = app.metric[0].value, app.metric[1].value
    open_tab(app, "3. See the impact")
    result = app.table[0].value.loc["**Underwriting result**"]
    bracket = lambda x: f"**({x[1:]})**" if x.startswith("-") else f"**{x}**"
    assert result["No change (expected)"] == bracket(today)
    assert result["Your plan (expected)"] == bracket(plan)


def test_simulation_runs(app):
    open_tab(app, "4. Test the risk")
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
    open_tab(app, "5. Take action")
    assert "For **1** of them" in text(app)
    app.toggle(key="only_other").set_value(True).run(timeout=60)
    assert not app.exception
    assert list(app.dataframe[-1].value["other_policies"]) == ["home"]


PLANS = {
    "Charge the risk group a fair price": "We can afford to lose these customers",
    "Raise the risk group's price by up to 25%": "We can afford to lose these customers",
    "Stop insuring the risk group": "We can afford to lose these customers",
    "Raise everyone's price by 10%": "Be careful with this plan",
    "Do nothing": "This is where we are today",
}


@pytest.mark.parametrize("plan, title", PLANS.items())
def test_simple_view_judges_each_plan(simple, plan, title):
    simple.radio(key="choice").set_value(plan).run(timeout=60)
    assert not simple.exception
    boxes = [*simple.success, *simple.warning, *simple.info]
    assert [box.title for box in boxes] == [title]
    assert not simple.sidebar.slider  # no settings to understand


def test_simple_view_uses_plain_words(simple):
    shown = text(simple).lower()
    for word in ("walk-away", "loss ratio", "combined ratio", "cluster", "exposure"):
        assert word not in shown


def test_simple_and_detailed_agree(simple):
    before = [(m.label, m.value) for m in simple.metric[:2]]
    simple.segmented_control(key="mode").set_value("Detailed").run(timeout=60)
    for (label, value), metric in zip(before, simple.metric[:2], strict=True):
        assert float(value[3:-1].replace(",", "")) == abs(number(metric))
        assert ("loss" if number(metric) < 0 else "profit") in label


def test_more_leavers_keep_fewer_customers(simple):
    kept = lambda: float(simple.metric[2].value.split()[0])
    simple.radio(key="choice").set_value("Raise everyone's price by 10%")
    simple.segmented_control(key="reaction").set_value("Few leave").run(timeout=60)
    few = kept()
    simple.segmented_control(key="reaction").set_value("Many leave").run(timeout=60)
    assert kept() < few


def test_detailed_settings_survive_a_look_at_the_simple_view(app):
    app.slider(key="expenses").set_value(30).run(timeout=60)
    app.segmented_control(key="mode").set_value("Simple").run(timeout=60)
    app.segmented_control(key="mode").set_value("Detailed").run(timeout=60)
    assert app.slider(key="expenses").value == 30


def test_growing_a_good_cluster_adds_profit(app):
    before = number(app.metric[1])
    nobody = app.metric[2].value
    assert "Risk group" not in app.multiselect(key="grow_Region").options
    app.multiselect(key="grow_Region").set_value(["Arima"]).run(timeout=60)
    app.slider(key="grow_by").set_value(50).run(timeout=60)
    assert not app.exception
    assert number(app.metric[1]) > before
    assert app.metric[2].value == nobody  # the worst case has no new customers
    assert "Growing Arima by 50%" in text(app)
    for tab in ("3. See the impact", "4. Test the risk", "5. Take action"):
        open_tab(app, tab)


def test_growth_that_costs_too_much_gives_a_warning(app):
    app.slider(key="win_cost").set_value(60)
    app.slider(key="new_claims").set_value(50)
    app.multiselect(key="grow_Region").set_value(["Arima"]).run(timeout=60)
    assert "This growth may not pay for itself" in titles(app)
    assert "Not protected" in titles(app)


def test_the_computer_explains_what_it_found(app):
    assert "What the computer found by itself" in [s.value for s in app.subheader]
    assert "a year it had never seen" in text(app)


def test_map_of_losses_can_leave_out_the_risk_group(app):
    assert "Chaguanas" in text(app).split("regions lost money")[1][:40]
    app.toggle(key="map_without").set_value(True).run(timeout=60)
    assert not app.exception
    assert "0 of 2 regions lost money" in text(app)


def test_playing_the_years_ends_on_the_full_result(app, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    open_tab(app, "4. Test the risk")
    before = [m.value for m in app.markdown if m.value.startswith("**After")]
    play = next(b for b in app.button if b.label == "Play the 1,000 years")
    play.click().run(timeout=60)
    assert not app.exception
    assert [m.value for m in app.markdown if m.value.startswith("**After")] == before
    assert "After 1,000 years" in before[0]
