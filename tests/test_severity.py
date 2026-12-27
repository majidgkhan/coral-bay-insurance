import numpy as np
import pandas as pd
import pytest
from test_warehouse import write_tiny_raw

from coral_bay.risk.frequency import (
    RISK_GROUP_FORMULA,
    add_bands,
    add_risk_group,
    fit_glm,
)
from coral_bay.risk.severity import (
    cost_table,
    costing_share,
    expected_cost,
    fit_severity,
    gamma_deviance,
    load_claims,
    load_vehicles,
    price_check,
    severity_check,
)
from coral_bay.warehouse.build import build


def sample(n=20_000, seed=1):
    """Made-up vehicles; the average claim is 10% of car value, doubled in the risk group."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "driver_age": rng.choice([22, 45], n),
            "sum_insured": rng.choice([150_000.0, 350_000.0], n),
            "region": rng.choice(["Arima", "Chaguanas"], n),
            "usage": rng.choice(["private", "commercial"], n),
            "exposure": rng.uniform(0.2, 1.0, n),
        }
    )
    df = add_risk_group(add_bands(df))
    df["claims"] = rng.poisson(0.5 * df["exposure"])
    df["average_cost"] = 0.10 * df["sum_insured"] * (1 + df["risk_group"])
    return df


def claims_from(df, declined=0.0, seed=2):
    """One row per claim, with random costs; some claims are declined and cost 0."""
    rng = np.random.default_rng(seed)
    rows = df.loc[df.index.repeat(df["claims"])].reset_index(names="vehicle")
    cost = rng.gamma(2.0, rows["average_cost"] / 2.0)
    return rows.assign(incurred=np.where(rng.random(len(rows)) < declined, 0.0, cost))


def test_severity_finds_the_planted_effects():
    model = fit_severity(claims_from(sample()))
    assert model.params["np.log(sum_insured)"] == pytest.approx(1.0, abs=0.1)
    assert np.exp(model.params["risk_group"]) == pytest.approx(2.0, rel=0.1)


def test_declined_claims_are_left_out_of_severity_but_counted_in_the_share():
    claims = claims_from(sample(), declined=0.2)
    model = fit_severity(claims)
    assert model.nobs == (claims["incurred"] > 0).sum()
    assert costing_share(claims) == pytest.approx(0.8, abs=0.02)


def test_expected_cost_adds_up_and_scales_with_exposure():
    df = sample()
    claims = claims_from(df, declined=0.2)
    models = (
        fit_glm(df, RISK_GROUP_FORMULA),
        fit_severity(claims),
        costing_share(claims),
    )
    # Forgetting the declined claims would make this total about 25% too high
    total = expected_cost(df, *models).sum()
    assert total == pytest.approx(claims["incurred"].sum(), rel=0.03)
    full = expected_cost(df.assign(exposure=1.0), *models)
    half = expected_cost(df.assign(exposure=0.5), *models)
    assert np.allclose(half, full / 2)


def test_gamma_deviance_is_zero_when_perfect_and_worse_when_wrong():
    assert gamma_deviance([10, 20], [10, 20]) == pytest.approx(0)
    assert gamma_deviance([10, 20], [20, 10]) > 0


def test_cost_table():
    df = pd.DataFrame(
        {
            "risk_group": [1, 1],
            "exposure": [0.5, 0.5],
            "premium": [50.0, 50.0],
            "incurred": [300.0, 0.0],
            "expected": [100.0, 100.0],
        }
    )
    row = cost_table(df).iloc[0]
    assert row["actual_vs_expected"] == 1.5
    assert row["pure_premium"] == 200
    assert row["expected_loss_ratio"] == 2.0


def test_severity_check_beats_one_average_and_skips_declined_claims():
    claims = claims_from(sample(), declined=0.2)
    claims["year"] = np.random.default_rng(3).choice([2024, 2025, 2026], len(claims))
    errors, costs = severity_check(claims)
    assert errors["Severity GLM"] < errors["Same cost for every claim"]
    paid_now = (claims["year"] == 2026) & (claims["incurred"] > 0)
    assert costs["claims"].sum() == paid_now.sum()
    assert np.allclose(costs["actual"], costs["expected"], rtol=0.1)


def test_price_check_learns_only_from_the_earlier_years():
    df = sample()
    df["year"] = np.random.default_rng(3).choice([2024, 2025, 2026], len(df))
    claims = claims_from(df)
    cost = claims.groupby("vehicle")["incurred"].sum()
    df = df.assign(premium=1.0, incurred=cost.reindex(df.index, fill_value=0.0))
    before = price_check(claims, df)
    assert before["actual_vs_expected"].between(0.9, 1.1).all()

    # Changing what happened in the test year must not change what we expected
    late, late_claims = df["year"] == 2026, claims["year"] == 2026
    df.loc[late, ["claims", "incurred"]] *= 10
    claims.loc[late_claims, "incurred"] *= 10
    assert np.allclose(price_check(claims, df)["expected"], before["expected"])


def test_queries_run_and_agree_on_total_cost(tmp_path, monkeypatch):
    write_tiny_raw(tmp_path / "raw")
    build(tmp_path / "raw", tmp_path / "wh.duckdb")
    monkeypatch.setenv("CORAL_BAY_WAREHOUSE", str(tmp_path / "wh.duckdb"))
    claims, vehicles = load_claims(), load_vehicles()
    assert len(claims) == vehicles["claims"].sum() > 0
    assert claims["incurred"].sum() == vehicles["incurred"].sum()
