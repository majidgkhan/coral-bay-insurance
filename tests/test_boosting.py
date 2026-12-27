import numpy as np
import pandas as pd
import pytest

from coral_bay.risk import boosting
from coral_bay.risk.boosting import choose_settings, fit_boosted, lift_table
from coral_bay.risk.frequency import INTERACTION_FORMULA, add_bands, fit_glm, predict

SETTINGS = {"num_leaves": 8, "min_data_in_leaf": 200}


def sample(n=30_000, seed=1):
    """Made-up drivers where only young people WITH expensive cars are high risk."""
    rng = np.random.default_rng(seed)
    age = rng.choice([22, 45], n)
    value = rng.choice([150_000.0, 350_000.0], n)
    exposure = rng.uniform(0.2, 1.0, n)
    rate = np.where((age < 25) & (value > 300_000), 0.60, 0.10)
    df = pd.DataFrame(
        {
            "year": rng.choice([2024, 2025], n),
            "driver_age": age,
            "sum_insured": value,
            "region": rng.choice(["Arima", "Chaguanas"], n),
            "usage": rng.choice(["private", "commercial"], n),
            "exposure": exposure,
            "claims": rng.poisson(rate * exposure),
        }
    )
    return add_bands(df)


def test_exposure_is_counted_exactly_once():
    df = sample()
    model = fit_boosted(df, SETTINGS, 100)
    full = model.predict(df.assign(exposure=1.0))
    half = model.predict(df.assign(exposure=0.5))
    assert np.allclose(half, full / 2)
    # Forgetting exposure in training, or counting it twice, would break this total
    assert model.predict(df).sum() == pytest.approx(df["claims"].sum(), rel=0.03)


def test_lightgbm_finds_a_combination_the_glm_misses():
    df = sample()
    risky = df[(df["driver_age"] < 25) & (df["sum_insured"] > 300_000)]
    actual = risky["claims"].sum()
    boosted = fit_boosted(df, SETTINGS, 300).predict(risky).sum()
    glm = predict(fit_glm(df), risky).sum()
    assert boosted == pytest.approx(actual, rel=0.02)
    assert glm < 0.95 * actual


def test_glm_with_the_interaction_also_finds_the_combination():
    df = sample()
    risky = df[(df["driver_age"] < 25) & (df["sum_insured"] > 300_000)]
    expected = predict(fit_glm(df, INTERACTION_FORMULA), risky).sum()
    assert expected == pytest.approx(risky["claims"].sum(), rel=0.02)


def test_choosing_settings_refuses_the_test_year():
    df = sample(1_000)
    with pytest.raises(ValueError, match="test year"):
        choose_settings(pd.concat([df, df.assign(year=2026)]))


def test_choosing_settings_returns_one_from_the_grid(monkeypatch):
    monkeypatch.setattr(boosting, "GRID", [SETTINGS])
    settings, rounds, error = choose_settings(sample(5_000))
    assert settings == SETTINGS
    assert rounds >= 1
    assert error > 0


def test_lift_table_keeps_every_claim_and_ranks_by_risk():
    df = sample()
    lift = lift_table(df, predict(fit_glm(df), df))
    assert list(lift["band"]) == list(range(1, 11))
    assert lift["claims"].sum() == df["claims"].sum()
    assert lift["exposure"].sum() == pytest.approx(df["exposure"].sum())
    assert lift["expected_rate"].is_monotonic_increasing
