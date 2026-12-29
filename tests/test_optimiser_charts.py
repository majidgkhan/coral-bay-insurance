"""The pictures on the optimiser page: they must agree with the numbers."""

import json

import numpy as np
import pandas as pd
import pytest

from coral_bay.app.optimiser_charts import (
    MAP_FILE,
    frontier_curve,
    money_flow,
    question_tree,
    region_map,
    region_results,
    shade,
    tail_bars,
    year_bars,
)
from coral_bay.risk.portfolio import Assumptions
from coral_bay.risk.scenarios import Market, Plan, outcome
from coral_bay.risk.statement import by_cluster, who_pays


def test_the_map_has_every_region_but_arima():
    shapes = json.loads(MAP_FILE.read_text())["features"]
    regions = {s["properties"]["region"] for s in shapes}
    assert len(regions) == 13
    assert {"Mayaro-Rio Claro", "Chaguanas", "Diego Martin"} <= regions
    assert not {"Arima", "Tobago"} & regions


def test_region_results_by_hand():
    rows = pd.DataFrame(
        {
            "year": 2026,
            "region": ["Arima", "Arima", "Chaguanas"],
            "risk_group": [0, 1, 0],
            "exposure": 1.0,
            "premium": 100.0,
            "incurred": [50.0, 200.0, 60.0],
        }
    )
    both = region_results(rows, 2026, Assumptions(0.25), with_risk_group=True)
    rest = region_results(rows, 2026, Assumptions(0.25), with_risk_group=False)
    assert both.loc["Arima", "per_100"] == pytest.approx(-50)
    assert rest.loc["Arima", "per_100"] == pytest.approx(25)
    layers = json.loads(region_map(both).to_json())["layers"]
    assert len(layers[2]["data"]) == 2  # regions without customers get no number


def test_losses_are_red_and_profits_blue():
    red, blue = shade(-40), shade(40)
    assert red[0] > red[2]
    assert blue[2] > blue[0]
    assert shade(-400) == red  # stronger losses do not run off the scale


CARS = pd.DataFrame(
    {
        "exposure": 1.0,
        "premium": 100.0,
        "expected": [50.0, 60.0, 140.0, 100.0],
    }
)
NAMES = pd.Series(["a", "b", "c", "c"])


@pytest.mark.parametrize("fixed", [0.0, 0.4])
def test_clusters_add_up_to_the_whole_result(fixed):
    plan = Plan(np.array([0, 0.1, 0.5, 0]), np.array([False] * 3 + [True]))
    market = Market(fixed_share=fixed)
    parts = by_cluster(CARS, plan, NAMES, market, Assumptions())
    assert parts.sum() == pytest.approx(
        outcome(CARS, plan, market, Assumptions())["profit"]
    )


@pytest.mark.parametrize(
    "profits, ours",
    [
        ({"a": 10, "b": 5, "c": -20}, ("Our own money", 5)),
        ({"a": 10, "b": 5, "c": -6}, ("Profit we keep", 9)),
    ],
)
def test_money_into_the_pot_equals_money_out(profits, ours):
    flows = who_pays(pd.Series(profits, dtype=float))
    into = flows.loc[flows["target"] == "Shared pot", "amount"].sum()
    out = flows.loc[flows["source"] == "Shared pot", "amount"].sum()
    assert into == pytest.approx(out)
    row = flows[(flows["source"] == ours[0]) | (flows["target"] == ours[0])]
    assert row["amount"].item() == ours[1]


def test_many_clusters_are_grouped_so_the_diagram_stays_readable():
    profits = pd.Series({f"g{i}": i + 1.0 for i in range(30)})
    flows = who_pays(profits)
    assert len(flows) == 7
    assert flows["amount"][:6].sum() == pytest.approx(profits.sum())
    names = {n["name"] for n in money_flow(flows)["series"][0]["data"]}
    links = money_flow(flows)["series"][0]["links"]
    assert {x["source"] for x in links} | {x["target"] for x in links} == names


def test_question_tree_marks_the_groups_that_lose_money():
    tree = question_tree(
        {"ask": "Young?", "yes": {"loss_ratio": 1.6}, "no": {"loss_ratio": 0.5}}, 0.75
    )
    yes, no = tree["series"][0]["data"][0]["children"]
    assert "Yes. LOSES MONEY" in yes["name"]
    assert "No. Makes money" in no["name"]


def test_every_year_is_in_a_bar_and_the_axis_does_not_move():
    rng = np.random.default_rng(1)
    years = pd.DataFrame(
        {"Your plan": rng.normal(20, 15, 1000), "Do nothing": rng.normal(-5, 18, 1000)}
    )
    few, full = year_bars(years, 10), year_bars(years, 1000)
    assert few["dataset"]["source"]["Your plan"].sum() == 10
    assert full["dataset"]["source"]["Do nothing"].sum() == 1000
    assert few["yAxis"]["max"] == full["yAxis"]["max"]
    assert list(few["dataset"]["source"]["profit"]) == list(
        full["dataset"]["source"]["profit"]
    )


def test_the_tail_is_the_worst_one_in_twenty_years():
    years = pd.DataFrame({"a": np.arange(1000.0) / 10, "b": np.zeros(1000)})
    chart = tail_bars(years, "a")
    data = chart["dataset"]["source"]
    assert data["worst"].sum() == 50
    assert data["others"].sum() == 950
    assert data.loc[data["worst"] > 0, "profit"].tolist() == ["0"]
    assert chart["xAxis"] == tail_bars(years, "b")["xAxis"]


def test_the_frontier_marks_your_choice():
    line = pd.DataFrame(
        {
            "safety": [0, 50, 100],
            "bad": [-9.0, -7.0, -6.0],
            "average": [20.0, 19.0, 17.0],
        }
    )
    marks = frontier_curve(line, 50)["series"][0]["markPoint"]["data"]
    assert marks[0]["coord"] == [-7.0, 19.0]
    assert len(frontier_curve(line, None)["series"][0]["markPoint"]["data"]) == 2
