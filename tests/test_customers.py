"""The client scorecard and its page."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest
from test_model_page import made_up_table, tiny_warehouse  # noqa: F401 (a fixture)

import coral_bay.risk.customers
import coral_bay.risk.severity
from coral_bay.risk.customers import (
    LET_GO,
    Settings,
    best_own_claims,
    choose,
    did_it_work,
    history,
    other_value,
    remove_lowest_scores,
    score_clients,
)
from coral_bay.risk.portfolio import Assumptions, set_prices

ASSUME = Assumptions(0.25, 0.05)
LINES = pd.DataFrame(
    {
        "line": ["home", "commercial property"],
        "price": [1000.0, 5000.0],
        "loss_ratio": [0.55, 0.50],
    }
)
HOLDINGS = pd.DataFrame({"customer_id": ["good"], "line": ["home"], "price": [1000.0]})
PAST = pd.DataFrame(
    {"own_factor": [2.0, 0.0], "lr_2025": [1.2, 0.0]}, index=["good", "bad"]
)


def cars():
    df = pd.DataFrame(
        {
            "customer_id": ["good", "bad", "new"],
            "policy_id": ["P1", "P2", "P3"],
            "vehicle_id": ["V1", "V2", "V3"],
            "region": "Arima",
            "driver_age": [50, 22, 40],
            "exposure": 1.0,
            "premium": 100.0,
            "expected": [50.0, 150.0, 70.0],
            "risk_group": [0, 1, 0],
        }
    )
    return set_prices(df, ASSUME)


def score(settings):
    return score_clients(cars(), PAST, HOLDINGS, LINES, settings, ASSUME)


def test_the_score_by_hand():
    settings = Settings(
        price=100, lifetime=0, cross_sell=0, renewal=0.54, discount=0.08
    )
    out = score(settings)
    assert settings.years == pytest.approx(2)
    assert out.loc["good", "score"] == pytest.approx(50 + 50 * 0.25 / 0.40)
    assert out.loc["bad", "score"] == 0
    assert list(out.index) == ["good", "new", "bad"]
    # motor makes 25 a year, home 1000 x (0.75 - 0.55) = 200, for 2 years
    assert out.loc["good", "lifetime_value"] == pytest.approx(2 * (25 + 200))
    assert out.loc["bad", "lifetime_value"] == pytest.approx(2 * -75)


def test_cross_sell_only_counts_what_a_client_does_not_hold():
    out = score(Settings(renewal=0.54))
    # nobody holds a commercial policy, and half of the older clients hold a home one
    assert out.loc["good", "cross_sell"] == 0
    assert out.loc["new", "cross_sell"] == pytest.approx(0.5 * 200 * 2)
    assert out.loc["bad", "cross_sell"] == 0


def test_own_claims_move_the_prediction_only_when_asked():
    assert score(Settings()).loc["good", "predicted_lr"] == pytest.approx(0.5)
    half = score(Settings(own_claims=0.5))
    assert half.loc["good", "predicted_lr"] == pytest.approx(0.75)
    assert half.loc["bad", "predicted_lr"] == pytest.approx(0.75)
    assert half.loc["new", "predicted_lr"] == pytest.approx(0.7)  # no history


def test_a_profitable_client_is_never_let_go():
    out = score(Settings())
    assert choose(out, 100)["bad"] == LET_GO
    assert choose(out, 100)["good"] == "Low score, worth keeping"
    assert choose(out, 0)["bad"] == "Review price"


def simulated(real_difference: bool, n=30_000):
    """Clients whose risk is, or is not, their own. The models expect 1 for everyone."""
    rng = np.random.default_rng(5)
    risk = rng.choice([0.2, 1.8], n) if real_difference else np.ones(n)
    parts = [
        pd.DataFrame(
            {
                "customer_id": np.arange(n),
                "vehicle_id": np.arange(n),
                "year": year,
                "region": "Arima",
                "driver_age": 40,
                "risk_group": 0,
                "premium": 1.5,
                "expected": 1.0,
                "claims": (claims := rng.poisson(risk)),
                "incurred": claims.astype(float),
            }
        )
        for year in (2024, 2025, 2026)
    ]
    return pd.concat(parts, ignore_index=True)


def test_past_claims_count_only_when_they_predict():
    assert best_own_claims(simulated(real_difference=False)) <= 0.05
    assert best_own_claims(simulated(real_difference=True)) >= 0.2


def test_learning_never_looks_at_the_test_year():
    rows = simulated(real_difference=True, n=3000)
    spoiled = rows.assign(incurred=rows["incurred"].where(rows["year"] < 2026, 99.0))
    assert best_own_claims(rows) == best_own_claims(spoiled)


def test_history_by_hand():
    rows = pd.DataFrame(
        {
            "customer_id": "a",
            "year": [2024, 2025],
            "premium": [100.0, 100.0],
            "incurred": [0.0, 300.0],
            "expected": 60.0,
            "claims": [0, 1],
        }
    )
    out = history(rows).loc["a"]
    assert out["lr_2024"] == 0
    assert out["lr_2025"] == 3
    assert out["own_factor"] == pytest.approx(300 / 120)


def test_ties_are_not_ranked_in_list_order():
    """Later clients cost more here. A score that says nothing must not find that."""
    n = 20_000
    rows = pd.DataFrame(
        {"customer_id": range(n), "premium": 1.0, "incurred": np.arange(n) / n}
    )
    clients = pd.DataFrame(index=range(n))
    fifths = did_it_work(clients, rows, pd.Series(0.0, range(n)))
    assert fifths.max() - fifths.min() < 4


@pytest.mark.parametrize(
    "keep, gone", [(0.60, [False, True, False]), (0.90, [False] * 3)]
)
def test_lowest_scores_are_removed_while_enough_customers_remain(keep, gone):
    owners = cars()[["policy_id", "customer_id"]]
    rows = cars().drop(columns="customer_id")
    plan = remove_lowest_scores(rows, owners, HOLDINGS, LINES, keep, ASSUME)
    assert list(plan.removed) == gone
    assert not plan.change.any()


def test_other_value_is_shared_over_a_clients_cars():
    rows = pd.concat([cars(), cars().iloc[:1].assign(policy_id="P4")])
    owners = rows[["policy_id", "customer_id"]]
    out = other_value(rows.drop(columns="customer_id"), owners, HOLDINGS, LINES, ASSUME)
    # "good" earns 200 on a home policy, over two cars
    assert out[0] == out[3] == pytest.approx(100)


# --- The page ---
PAGE = str(Path(__file__).parent.parent / "pages" / "8_Client_scores.py")


@pytest.fixture
def app(tiny_warehouse, monkeypatch):  # noqa: F811
    df = made_up_table()
    ids = [f"PO{i}" for i in range(len(df))]
    df = df.assign(policy_id=ids, vehicle_id=ids, status="active")
    df["premium"] = 0.05 * df["sum_insured"] * df["exposure"]
    claims = df.loc[df.index.repeat(df["claims"])].reset_index(names="row")
    claims["incurred"] = 0.10 * claims["sum_insured"]
    cost = claims.groupby("row")["incurred"].sum()
    df["incurred"] = cost.reindex(df.index, fill_value=0.0)
    owners = pd.DataFrame(
        {
            "policy_id": ids,
            "customer_id": [f"CU{i % 3000:04d}" for i in range(len(ids))],
        }
    )
    holdings = pd.DataFrame(
        {"customer_id": ["CU0001"], "line": ["home"], "price": [1000.0]}
    )
    monkeypatch.setattr(coral_bay.risk.severity, "load_claims", lambda: claims)
    monkeypatch.setattr(coral_bay.risk.severity, "load_vehicles", lambda: df)
    monkeypatch.setattr(coral_bay.risk.customers, "load_owners", lambda: owners)
    monkeypatch.setattr(coral_bay.risk.customers, "load_holdings", lambda: holdings)
    monkeypatch.setattr(coral_bay.risk.customers, "load_lines", lambda: LINES)
    page = AppTest.from_file(PAGE).run(timeout=60)
    assert not page.exception
    return page


def test_the_page_finds_a_client(app):
    app.text_input(key="search").set_value("cu0001").run(timeout=60)
    assert not app.exception
    assert list(app.dataframe[1].value["customer_id"]) == ["CU0001"]
    assert "CU0001: score" in " ".join(m.value for m in app.markdown)


def test_no_match_and_no_weights_do_not_break_the_page(app):
    app.text_input(key="search").set_value("nobody").run(timeout=60)
    assert not app.exception
    assert "No client matches" in app.info[0].value
    for key in ("w_price", "w_life", "w_cross"):
        app.slider(key=key).set_value(0)
    app.text_input(key="search").set_value("").run(timeout=60)
    assert not app.exception


def test_a_higher_cut_lets_more_clients_go(app):
    def let_go():
        table = app.dataframe[0].value.set_index("action")["clients"]
        return table.get(LET_GO, 0)

    app.slider(key="cut").set_value(0).run(timeout=60)
    none = let_go()
    app.slider(key="cut").set_value(60).run(timeout=60)
    assert none == 0 < let_go()


def test_page_explains_when_there_are_too_few_claims(tiny_warehouse):  # noqa: F811
    page = AppTest.from_file(PAGE).run(timeout=30)
    assert not page.exception
    assert "need motor claims" in page.warning[0].value
