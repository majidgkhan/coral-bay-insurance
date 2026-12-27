"""LightGBM claim frequency model, compared with the GLM on the same test year.

Run with:  uv run python -m coral_bay.risk.boosting
"""

from dataclasses import dataclass
from itertools import product

import lightgbm as lgb
import numpy as np
import pandas as pd

from coral_bay.risk.frequency import (
    INTERACTION_FORMULA,
    RISK_GROUP_FORMULA,
    TEST_YEAR,
    fit_glm,
    load_table,
    poisson_deviance,
    predict,
)

VALIDATION_YEAR = (
    TEST_YEAR - 1
)  # settings are chosen on this year, never on the test year

FEATURES = ["driver_age", "sum_insured", "region", "usage"]
MAX_ROUNDS = 1000
FIXED = {
    "objective": "poisson",
    "learning_rate": 0.05,
    "seed": 1,
    "deterministic": True,
    "force_row_wise": True,
    "verbosity": -1,
}
# num_leaves: how complex each tree may be. min_data_in_leaf: how many rows a group needs.
GRID = [
    {"num_leaves": leaves, "min_data_in_leaf": rows}
    for leaves, rows in product([4, 8, 16], [200, 500, 1000])
]


@dataclass
class Boosted:
    booster: lgb.Booster
    average: float  # claims per vehicle-year in the training data

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Expected claims. LightGBM leaves out the starting score, so we put it back here."""
        return (
            self.booster.predict(features(df))
            * self.average
            * df["exposure"].to_numpy()
        )


def features(df: pd.DataFrame) -> pd.DataFrame:
    return df[FEATURES].astype({"region": "category", "usage": "category"})


def dataset(df: pd.DataFrame, average: float, reference=None) -> lgb.Dataset:
    """The starting score does the offset's job: average rate x time insured, on the log scale."""
    return lgb.Dataset(
        features(df),
        label=df["claims"],
        init_score=np.log(average * df["exposure"]),
        reference=reference,
    )


def average_rate(df: pd.DataFrame) -> float:
    return df["claims"].sum() / df["exposure"].sum()


def fit_boosted(train: pd.DataFrame, settings: dict, rounds: int) -> Boosted:
    average = average_rate(train)
    booster = lgb.train(
        FIXED | settings, dataset(train, average), num_boost_round=rounds
    )
    return Boosted(booster, average)


def choose_settings(history: pd.DataFrame) -> tuple[dict, int, float]:
    """Fit on the earlier years, score on the validation year, keep the best settings."""
    if (history["year"] >= TEST_YEAR).any():
        raise ValueError("Settings must not be chosen using the test year")
    fit_part = history[history["year"] < VALIDATION_YEAR]
    check = history[history["year"] == VALIDATION_YEAR]
    average = average_rate(fit_part)

    results = []
    for settings in GRID:
        train_set = dataset(fit_part, average)
        booster = lgb.train(
            FIXED | settings,
            train_set,
            num_boost_round=MAX_ROUNDS,
            valid_sets=[dataset(check, average, reference=train_set)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        expected = Boosted(booster, average).predict(check)
        error = poisson_deviance(check["claims"], expected)
        results.append((settings, booster.best_iteration, error))
    return min(results, key=lambda r: r[2])


def lift_table(df: pd.DataFrame, expected, bands: int = 10) -> pd.DataFrame:
    """Sort vehicles from low to high predicted risk, cut into bands of equal exposure.

    A useful model has actual_rate rising from band 1 to the last band.
    """
    df = df.assign(expected=np.asarray(expected))
    df = df.assign(rate=df["expected"] / df["exposure"]).sort_values(
        "rate", kind="stable"
    )
    middle = df["exposure"].cumsum() - df["exposure"] / 2
    share = middle / df["exposure"].sum()
    df["band"] = (share * bands).astype(int) + 1
    out = df.groupby("band", as_index=False)[["exposure", "claims", "expected"]].sum()
    return out.assign(
        expected_rate=out["expected"] / out["exposure"],
        actual_rate=out["claims"] / out["exposure"],
    )


def compare_models(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Train every model on the earlier years and predict the test year.

    Returns the test rows, one column of expected claims per model, and the
    LightGBM settings that were chosen.
    """
    history = table[table["year"] < TEST_YEAR]
    test = table[table["year"] == TEST_YEAR]
    settings, rounds, error = choose_settings(history)
    expected = pd.DataFrame(
        {
            "Same rate for everyone": average_rate(history) * test["exposure"],
            "GLM": predict(fit_glm(history), test),
            "GLM + age x car value": predict(
                fit_glm(history, INTERACTION_FORMULA), test
            ),
            "GLM + risk group": predict(fit_glm(history, RISK_GROUP_FORMULA), test),
            "LightGBM": fit_boosted(history, settings, rounds).predict(test),
        },
        index=test.index,
    )
    return test, expected, settings | {"trees": rounds, "validation_error": error}


def model_summary(test: pd.DataFrame, expected: pd.DataFrame) -> pd.DataFrame:
    """One row per model: its error, and the claims it expected for the risk group."""
    in_group = test["risk_group"] == 1
    return pd.DataFrame(
        {
            "model": expected.columns,
            "error": [poisson_deviance(test["claims"], expected[m]) for m in expected],
            "risk_group_claims": [expected.loc[in_group, m].sum() for m in expected],
        }
    )


def worst_groups(test: pd.DataFrame, expected: pd.DataFrame) -> pd.DataFrame:
    """The 10 groups the plain GLM underestimates most: actual / expected, by model."""
    keys = ["age_band", "value_band", "region"]
    models = [m for m in expected if m != "Same rate for everyone"]
    totals = (
        test[[*keys, "exposure", "claims"]]
        .join(expected[models])
        .groupby(keys, as_index=False)
        .sum()
    )
    ratios = totals.assign(**{m: totals["claims"] / totals[m] for m in models})
    return ratios[ratios["exposure"] >= 30].nlargest(10, "GLM")


def main() -> None:
    test, expected, chosen = compare_models(load_table())
    print(f"LightGBM settings, chosen on {VALIDATION_YEAR}: {chosen}")

    actual = test.loc[test["risk_group"] == 1, "claims"].sum()
    print(f"\n{TEST_YEAR} results: error (lower is better), and expected claims")
    print(f"for the risk group, which really had {actual} claims")
    summary = model_summary(test, expected)
    print(summary.round({"error": 5, "risk_group_claims": 0}).to_string(index=False))

    for name in expected.columns[1:]:
        print(f"\nLift table: {name}")
        print(lift_table(test, expected[name]).round(3).to_string(index=False))

    print("\nGroups the GLM underestimates most: actual / expected claims, by model")
    print(worst_groups(test, expected).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
