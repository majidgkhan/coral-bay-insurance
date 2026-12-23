"""Choose a chart from the shape of a query result. No AI here: plain, testable rules.

    one row, one number           -> a big metric
    a time column + numbers       -> line chart (one line per category, if there is one)
    a category column + numbers   -> bar chart
    anything else                 -> table only
"""

from dataclasses import dataclass

import pandas as pd

TIME_COLUMNS = {"year", "loss_year", "month", "year_month", "quarter", "date", "loss_date"}
MAX_BARS = 25  # more bars than this can't be read; show the table instead


@dataclass
class ChartSpec:
    kind: str  # "metric", "line", "bar" or "table"
    x: str | None = None
    y: list[str] | None = None
    series: str | None = None  # category column that splits the lines or bars


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
            and c.lower() not in TIME_COLUMNS]


def choose_chart(df: pd.DataFrame) -> ChartSpec:
    numbers = numeric_columns(df)
    if df.empty or not numbers:
        return ChartSpec("table")

    if len(df) == 1 and len(numbers) == 1:
        return ChartSpec("metric", y=numbers)

    others = [c for c in df.columns if c not in numbers]
    time = next((c for c in others if c.lower() in TIME_COLUMNS), None)
    categories = [c for c in others if c != time]

    if time:
        # one line per category if there is exactly one category column and one measure
        if len(categories) == 1 and len(numbers) == 1:
            return ChartSpec("line", x=time, y=numbers, series=categories[0])
        if not categories:
            return ChartSpec("line", x=time, y=numbers)
        return ChartSpec("table")

    if len(categories) == 1 and len(df) <= MAX_BARS:
        return ChartSpec("bar", x=categories[0], y=numbers[:1])
    return ChartSpec("table")


def chart_data(df: pd.DataFrame, spec: ChartSpec) -> pd.DataFrame:
    """Reshape the result into what st.line_chart / st.bar_chart expect: x as the index."""
    if spec.series:
        data = df.pivot_table(index=spec.x, columns=spec.series, values=spec.y[0], aggfunc="sum")
        data.columns = [str(c) for c in data.columns]
    else:
        data = df.set_index(spec.x)[spec.y]
    # Years as text, so the axis reads 2024 rather than 2,024
    data.index = data.index.astype(str)
    return data
