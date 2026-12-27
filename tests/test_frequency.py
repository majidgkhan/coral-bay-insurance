import numpy as np
import pandas as pd
import pytest

from coral_bay.risk.frequency import (
    RISK_GROUP_FORMULA,
    actual_vs_expected,
    add_bands,
    add_risk_group,
    fit_glm,
    poisson_deviance,
    predict,
)


def sample(n=20_000, seed=1):
    """Made-up drivers where under-25s really do claim three times as often."""
    rng = np.random.default_rng(seed)
    age = rng.choice([22, 45], n)
    exposure = rng.uniform(0.2, 1.0, n)
    df = pd.DataFrame(
        {
            "driver_age": age,
            "sum_insured": rng.choice([150_000.0, 350_000.0], n),
            "region": rng.choice(["Arima", "Chaguanas"], n),
            "usage": rng.choice(["private", "commercial"], n),
            "exposure": exposure,
            "claims": rng.poisson(np.where(age < 25, 0.30, 0.10) * exposure),
        }
    )
    return add_bands(df)


def test_band_edges():
    df = add_bands(pd.DataFrame({"driver_age": [24, 25], "sum_insured": [1.0, 1.0]}))
    assert list(df["age_band"]) == ["[21, 25)", "[25, 30)"]


def test_glm_finds_the_real_difference_between_ages():
    df = sample()
    model = fit_glm(df)
    effect = np.exp(model.params["C(age_band)[T.[40, 50)]"])
    assert effect == pytest.approx(1 / 3, abs=0.05)


def test_half_the_exposure_means_half_the_expected_claims():
    df = sample()
    model = fit_glm(df)
    full = predict(model, df.assign(exposure=1.0))
    half = predict(model, df.assign(exposure=0.5))
    assert np.allclose(half, full / 2)


def test_deviance_is_zero_when_perfect_and_worse_when_wrong():
    assert poisson_deviance([1, 2], [1, 2]) == pytest.approx(0)
    assert poisson_deviance([0, 2], [1, 1]) > 0


def test_actual_vs_expected_ratio():
    df = pd.DataFrame(
        {"g": ["a", "a"], "exposure": [1, 1], "claims": [2, 1], "expected": [1, 1]}
    )
    assert actual_vs_expected(df, ["g"])["ratio"].iloc[0] == 1.5


def test_risk_group_needs_all_three_conditions():
    df = pd.DataFrame(
        {
            "driver_age": [24, 25, 24, 24],
            "sum_insured": [250_000.0, 250_000.0, 249_999.0, 250_000.0],
            "region": ["Chaguanas", "Chaguanas", "Chaguanas", "Arima"],
        }
    )
    assert list(add_risk_group(df)["risk_group"]) == [1, 0, 0, 0]


def test_risk_group_effect_is_recovered():
    df = add_risk_group(sample())
    extra = np.where(df["risk_group"] == 1, 3.0, 1.0)  # plant a tripled claim rate
    base = np.where(df["driver_age"] < 25, 0.30, 0.10)
    rng = np.random.default_rng(2)
    df["claims"] = rng.poisson(base * extra * df["exposure"])
    model = fit_glm(df, RISK_GROUP_FORMULA)
    assert np.exp(model.params["risk_group"]) == pytest.approx(3.0, rel=0.1)
