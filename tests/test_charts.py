import pandas as pd

from coral_bay.ai.charts import chart_data, choose_chart


def test_single_number_is_a_metric():
    spec = choose_chart(pd.DataFrame({"loss_ratio": [0.78]}))
    assert spec.kind == "metric"


def test_year_and_one_measure_is_a_line():
    df = pd.DataFrame({"year": [2024, 2025, 2026], "claim_frequency": [0.18, 0.18, 0.18]})
    spec = choose_chart(df)
    assert (spec.kind, spec.x, spec.series) == ("line", "year", None)


def test_year_line_and_measure_is_one_line_per_line_of_business():
    df = pd.DataFrame(
        {
            "line_of_business": ["motor", "motor", "home", "home"],
            "year": [2024, 2025, 2024, 2025],
            "loss_ratio": [0.59, 0.68, 0.40, 0.42],
        }
    )
    spec = choose_chart(df)
    assert (spec.kind, spec.x, spec.series) == ("line", "year", "line_of_business")
    wide = chart_data(df, spec)
    assert list(wide.columns) == ["home", "motor"]
    assert wide.loc["2025", "motor"] == 0.68


def test_category_and_measure_is_a_bar():
    df = pd.DataFrame({"agent_id": ["AG0012", "AG0038"], "avg_report_lag": [7.85, 7.86]})
    assert choose_chart(df).kind == "bar"


def test_too_many_categories_is_a_table():
    df = pd.DataFrame({"customer_id": [f"CU{i}" for i in range(100)], "total": range(100)})
    assert choose_chart(df).kind == "table"


def test_no_numbers_or_no_rows_is_a_table():
    assert choose_chart(pd.DataFrame({"region": ["Arima"]})).kind == "table"
    assert choose_chart(pd.DataFrame({"x": []})).kind == "table"


def test_several_measures_by_line_and_year_still_get_a_chart():
    df = pd.DataFrame(
        {
            "line_of_business": ["motor", "motor", "home", "home"],
            "year": [2024, 2025, 2024, 2025],
            "earned_premium": [100.0, 110.0, 50.0, 52.0],
            "loss_ratio": [0.59, 0.68, 0.40, 0.42],
        }
    )
    spec = choose_chart(df)
    assert (spec.kind, spec.series) == ("line", "line_of_business")
    assert spec.y == ["earned_premium", "loss_ratio"]
    assert chart_data(df, spec, "loss_ratio").loc["2025", "motor"] == 0.68
    assert chart_data(df, spec).loc["2025", "motor"] == 110.0  # first measure by default
