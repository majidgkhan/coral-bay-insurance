"""The Portfolio optimiser page."""

import time
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest
from test_model_page import made_up_table, tiny_warehouse  # noqa: F401 (a fixture)

import coral_bay.risk.scenarios
import coral_bay.risk.severity

PAGE = str(Path(__file__).parent.parent / "pages" / "4_Portfolio_optimiser.py")


@pytest.fixture
def best(tiny_warehouse, monkeypatch):  # noqa: F811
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
def app(best):
    """The page when the user sets the prices, cluster by cluster."""
    best.segmented_control(key="mode").set_value("I do").run(timeout=60)
    assert not best.exception
    return best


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
    today, plan, _, nobody = (number(m) for m in app.metric[:4])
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
    assert number(app.metric[4]) < 60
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


def ask(page, **wants):
    """Set the goal and press the button."""
    for key, value in wants.items():
        kind = {
            "keep": page.slider,
            "largest": page.select_slider,
            "method": page.selectbox,
        }
        kind.get(key, page.segmented_control)(key=key).set_value(value)
    find = next(b for b in page.button if b.label == "Find the best plan")
    find.click().run(timeout=60)
    assert not page.exception
    return page


def test_the_page_opens_with_a_plan_that_meets_the_goal(best):
    today, plan, average, nobody, kept = (number(m) for m in best.metric[:5])
    assert plan > today
    assert nobody > today
    assert kept >= 97
    assert today < average < plan
    assert "Protected" in titles(best)
    assert "The best plan for your goal" in [s.value for s in best.subheader]


def test_keeping_fewer_customers_makes_more_profit(best):
    results = []
    for keep in (99, 90, 80):
        ask(best, keep=keep)
        results.append(number(best.metric[1]))
        assert number(best.metric[4]) >= keep - 0.05
    assert results == sorted(results)
    assert results[0] < results[-1]


def test_raising_good_customers_earns_more_but_is_not_protected(best):
    ask(best, keep=85, reaction="5 in 100")
    before = number(best.metric[1])
    ask(best, good="Up to 10%")
    assert number(best.metric[1]) > before
    assert "Not protected" in titles(best)


def test_keeping_everyone_changes_nothing(best):
    ask(best, keep=100)
    assert best.metric[0].value == best.metric[1].value
    assert "all prices stay as they are" in text(best)
    for tab in ("3. See the impact", "4. Test the risk", "5. Take action"):
        open_tab(best, tab)
    assert "**0 cars**" in text(best)


def test_no_increase_is_above_the_limit(best):
    ask(best, keep=80, largest="25%", good="Up to 5%")
    open_tab(best, "5. Take action")
    assert best.dataframe[-1].value["change_percent"].max() <= 25


def test_every_step_works_for_the_best_plan(best):
    for tab in ("2. Why these customers", "3. See the impact", "4. Test the risk"):
        open_tab(best, tab)
    open_tab(best, "5. Take action")
    assert len(best.dataframe[-1].value)


def test_settings_survive_a_change_of_mode(best):
    ask(best, keep=90, reaction="20 in 100")
    best.slider(key="expenses").set_value(30).run(timeout=60)
    plan = best.metric[1].value
    best.segmented_control(key="mode").set_value("I do").run(timeout=60)
    assert best.segmented_control(key="reaction").value == "20 in 100"
    best.segmented_control(key="mode").set_value("The computer").run(timeout=60)
    assert best.slider(key="expenses").value == 30
    assert best.slider(key="keep").value == 90
    assert best.metric[1].value == plan


def test_growing_a_good_cluster_adds_profit(app):
    before = number(app.metric[1])
    nobody = app.metric[3].value
    assert "Risk group" not in app.multiselect(key="grow_Region").options
    app.multiselect(key="grow_Region").set_value(["Arima"]).run(timeout=60)
    app.slider(key="grow_by").set_value(50).run(timeout=60)
    assert not app.exception
    assert number(app.metric[1]) > before
    assert app.metric[3].value == nobody  # the worst case has no new customers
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
    open_tab(app, "2. Why these customers")
    assert "a year it had never seen" in text(app)


def test_map_of_losses_can_leave_out_the_risk_group(app):
    open_tab(app, "2. Why these customers")
    assert "Chaguanas" in text(app).split("regions lost money")[1][:40]
    app.toggle(key="map_without").set_value(True).run(timeout=60)
    assert not app.exception
    assert "0 of 2 regions lost money" in text(app)


def test_playing_the_years_ends_on_the_full_result(app, monkeypatch):
    wait = time.sleep  # shorter, not zero: the test tool itself needs to wait
    monkeypatch.setattr("time.sleep", lambda seconds: wait(min(seconds, 0.01)))
    open_tab(app, "4. Test the risk")
    before = [m.value for m in app.markdown if m.value.startswith("**After")]
    play = next(b for b in app.button if b.label == "Play the 1,000 years")
    play.click().run(timeout=60)
    assert not app.exception
    assert [m.value for m in app.markdown if m.value.startswith("**After")] == before
    assert "After 1,000 years" in before[0]


def boxes(app) -> str:
    return " ".join(b.value for b in [*app.warning, *app.info])


def test_a_plan_that_relies_on_our_guesses_gets_a_warning(best):
    assert "only if our guesses are right" not in boxes(best)
    assert "Is the extra risk worth it?" not in titles(best)
    ask(best, keep=80, good="Up to 10%", reaction="5 in 100")
    assert "only if our guesses are right" in boxes(best)
    assert "Is the extra risk worth it?" in titles(best)
    assert "of the 1,000 years" in boxes(best)


def test_the_average_matches_the_risk_step(best):
    shown = number(best.metric[2])
    open_tab(best, "4. Test the risk")
    table = next(d.value for d in best.dataframe if "chance" in d.value)
    assert table["average"].iloc[0] == pytest.approx(shown, abs=0.051)


def pick(page, start):
    """Choose the method whose name starts like this."""
    box = page.selectbox(key="method")
    box.set_value(next(o for o in box.options if o.startswith(start)))
    page.run(timeout=60)
    assert not page.exception


@pytest.mark.parametrize(
    "method", ["Safest", "Balance", "A good chance", "Ready", "Client score"]
)
def test_methods_that_let_clients_go_work_in_every_step(best, method):
    pick(best, method)
    ask(best, keep=80)
    assert number(best.metric[4]) >= 80 - 0.05
    assert number(best.metric[1]) > number(best.metric[0])
    for tab in ("3. See the impact", "4. Test the risk", "5. Take action"):
        open_tab(best, tab)
    assert "Do not renew" in set(best.dataframe[-1].value["action"])


def test_lifetime_value_only_changes_prices(best):
    pick(best, "Most lifetime")
    open_tab(best, "5. Take action")
    assert "Do not renew" not in set(best.dataframe[-1].value["action"])


def test_all_methods_are_shown_side_by_side(best):
    options = best.selectbox(key="method").options
    average = number(best.metric[2])
    best.segmented_control(key="show").set_value("All methods side by side")
    best.run(timeout=60)
    assert not best.exception
    table = best.dataframe[0].value.set_index("method")
    assert len(table) == 1 + len(options)
    # the same plan on the same years as the page for one method
    assert table.loc["Most profit", "average"] == pytest.approx(average, abs=0.051)
    assert table.loc["No change", ["raised", "stopped"]].tolist() == [0, 0]
    assert table.loc["Most profit", "stopped"] == 0
    assert (table["kept"] >= 97 - 0.05).all()
    best.segmented_control(key="show").set_value("One method in detail")
    best.run(timeout=60)
    assert number(best.metric[2]) == average


def test_full_weight_on_safety_is_the_tail_risk_method(best):
    pick(best, "Safest")
    safest = [m.value for m in best.metric]
    pick(best, "Balance")
    best.slider(key="safety").set_value(100).run(timeout=60)
    assert [m.value for m in best.metric] == safest
    open_tab(best, "6. Tail risk")
    assert "What does safety cost?" in [s.value for s in best.subheader]


def test_it_says_so_when_no_plan_is_safe_enough(best):
    pick(best, "A good chance")
    ask(best, keep=100)
    best.slider(key="chance").set_value(99).run(timeout=60)
    assert "No plan is that safe" in titles(best)
