"""Pictures for the Portfolio optimiser: a map, a question tree, flows and dots.

Each function turns numbers into a chart description. None of them change the numbers.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pydeck as pdk

from coral_bay.risk.optimise import WORST
from coral_bay.risk.portfolio import Assumptions

MAP_FILE = Path("docs/maps/trinidad_regions.geojson")
ARIMA = [-61.2825, 10.6325]  # not in the map file: it lies inside Tunapuna-Piarco

GAIN, LOSS, NEUTRAL = "#0068c9", "#d1493f", "#7d8492"
STRONGEST = 40  # profit per TT$100 of price that gets the strongest colour
MILLION = 1e6


def region_results(
    vehicles: pd.DataFrame, year: int, assume: Assumptions, with_risk_group: bool
) -> pd.DataFrame:
    """Actual profit of each region in one year, and per TT$100 of price."""
    rows = vehicles[vehicles["year"] == year]
    if not with_risk_group:
        rows = rows[rows["risk_group"] == 0]
    out = rows.groupby("region")[["exposure", "premium", "incurred"]].sum()
    out["profit"] = out["premium"] * (1 - assume.expenses) - out["incurred"]
    return out.assign(per_100=100 * out["profit"] / out["premium"])


def shade(per_100: float) -> list[int]:
    """Red for a loss, blue for a profit, grey near zero."""
    strength = min(abs(per_100) / STRONGEST, 1)
    end = np.array([0, 104, 201] if per_100 >= 0 else [209, 73, 63])
    middle = np.array([232, 232, 228])
    return [int(x) for x in middle + (end - middle) * strength]


def _middle(geometry: dict) -> list[float]:
    """The centre of the largest part of a region, for its label."""

    def area(ring) -> float:
        x, y = np.array(ring).T
        return float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]) / 2)

    shapes = geometry["coordinates"]
    rings = (
        [shapes[0]] if geometry["type"] == "Polygon" else [shape[0] for shape in shapes]
    )
    x, y = np.array(max(rings, key=lambda ring: abs(area(ring)))).T
    cross = x[:-1] * y[1:] - x[1:] * y[:-1]
    size = 3 * cross.sum()
    return [
        float(((x[:-1] + x[1:]) * cross).sum() / size),
        float(((y[:-1] + y[1:]) * cross).sum() / size),
    ]


def region_map(results: pd.DataFrame) -> pdk.Deck:
    """Trinidad, with each region coloured by profit for every TT$100 of price."""

    def facts(region: str) -> dict:
        if region not in results.index:
            return {"region": region, "colour": [245, 245, 245], "note": "No customers"}
        row = results.loc[region]
        word = "profit" if row["profit"] >= 0 else "loss"
        note = (
            f"TT${abs(row['per_100']):.0f} {word} for every TT$100 of price<br>"
            f"TT${abs(row['profit']) / MILLION:.1f}m {word} in total<br>"
            f"{row['exposure']:,.0f} cars"
        )
        return {
            "region": region,
            "colour": shade(row["per_100"]),
            "note": note,
            "label": f"{row['per_100']:+.0f}",
        }

    shapes = json.loads(MAP_FILE.read_text())
    labels = []
    for feature in shapes["features"]:
        feature["properties"] = facts(feature["properties"]["region"])
        place = _middle(feature["geometry"])
        labels.append(feature["properties"] | {"place": place})
    arima = facts("Arima") | {"place": ARIMA}
    line = [90, 90, 90]
    layers = [
        pdk.Layer(
            "GeoJsonLayer",
            shapes,
            get_fill_color="properties.colour",
            get_line_color=line,
            line_width_min_pixels=1,
            pickable=True,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            [arima],
            get_position="place",
            get_fill_color="colour",
            get_line_color=line,
            get_radius=1,
            radius_min_pixels=13,
            stroked=True,
            line_width_min_pixels=1,
            pickable=True,
        ),
        pdk.Layer(
            "TextLayer",
            [x for x in [*labels, arima] if "label" in x],
            get_position="place",
            get_text="label",
            get_size=13,
            get_color=[25, 25, 25],
        ),
    ]
    return pdk.Deck(
        layers,
        initial_view_state=pdk.ViewState(latitude=10.445, longitude=-61.42, zoom=8.45),
        views=[pdk.View(type="MapView", controller=False)],
        map_provider=None,  # our own shapes only: nothing is fetched from a map service
        tooltip={"html": "<b>{region}</b><br>{note}"},
    )


def question_tree(questions: dict, break_even: float) -> dict:
    """How the computer split customers into groups, from left to right."""

    def node(part: dict, reply: str = "") -> dict:
        if "ask" in part:
            words = (
                part["ask"].replace(" or ", "\nor ")
                if "region" in part["ask"]
                else (part["ask"])
            )
            return {
                "name": f"{reply}{words}",
                "itemStyle": {"color": NEUTRAL, "borderColor": NEUTRAL},
                "children": [node(part["yes"], "Yes. "), node(part["no"], "No. ")],
            }
        cost = 100 * part["loss_ratio"]
        colour = LOSS if part["loss_ratio"] > break_even else GAIN
        verdict = "LOSES MONEY" if part["loss_ratio"] > break_even else "Makes money"
        return {
            "name": f"{reply.strip()} {verdict}\nClaims TT${cost:.0f} per TT$100",
            "itemStyle": {"color": colour, "borderColor": colour},
            "symbolSize": 16,
        }

    return {
        "series": [
            {
                "type": "tree",
                "data": [node(questions)],
                "left": 16,
                "right": 170,
                "top": 24,
                "bottom": 24,
                "symbol": "circle",
                "symbolSize": 10,
                "expandAndCollapse": False,
                "edgeShape": "polyline",
                "edgeForkPosition": "88%",
                "label": {"position": "top", "align": "left", "fontSize": 12},
                "leaves": {"label": {"position": "right", "align": "left"}},
                "lineStyle": {"width": 2},
                "animationDuration": 1200,
            }
        ]
    }


def money_flow(flows: pd.DataFrame) -> dict:
    """A diagram of where the good clusters' profit goes. Widths are TT$ m."""
    colours = {"good": GAIN, "own": NEUTRAL, "bad": LOSS, "kept": GAIN}
    nodes = {"Shared pot": NEUTRAL}
    for row in flows.itertuples():
        outside = row.target if row.source == "Shared pot" else row.source
        nodes[outside] = colours[row.kind]
    amounts = {
        (r.target if r.source == "Shared pot" else r.source): r.amount
        for r in flows.itertuples()
    }

    def label(name: str) -> str:
        return f"{name} {amounts[name] / MILLION:.1f}" if name in amounts else name

    return {
        "tooltip": {"valueFormatter": "%.1f"},
        "series": [
            {
                "type": "sankey",
                "left": 8,
                "right": 150,
                "top": 8,
                "bottom": 8,
                "nodeGap": 12,
                "draggable": False,
                "layoutIterations": 0,
                "data": [
                    {"name": label(name), "itemStyle": {"color": colour}}
                    for name, colour in nodes.items()
                ],
                "links": [
                    {
                        "source": label(r.source),
                        "target": label(r.target),
                        "value": round(float(r.amount) / MILLION, 2),
                        "lineStyle": {"color": colours[r.kind], "opacity": 0.3},
                    }
                    for r in flows.itertuples()
                ],
            }
        ],
    }


def year_bars(years: pd.DataFrame, count: int, width: int = 5) -> dict:
    """How often each profit came up in the first count years.

    The axes are set by all the years, so the bars grow into place when it is played.
    """
    low = width * np.floor(years.min().min() / width)
    high = width * np.ceil(years.max().max() / width)
    edges = np.arange(low, high + width, width)
    most = max(np.histogram(years[name], edges)[0].max() for name in years)
    data = pd.DataFrame({"profit": [f"{x:.0f}" for x in edges[:-1]]})
    for name in years:
        data[name] = np.histogram(years[name][:count], edges)[0]
    zero = {"xAxis": "0", "label": {"formatter": "Break-even"}}
    return {
        "legend": {"top": 0},
        "grid": {"left": 8, "right": 16, "top": 48, "bottom": 28},
        "tooltip": {"trigger": "axis"},
        "dataset": {"source": data},
        "xAxis": {
            "type": "category",
            "name": "Profit in the year (TT$ m)",
            "nameLocation": "middle",
            "nameGap": 28,
        },
        "yAxis": {
            "type": "value",
            "max": int(np.ceil(most / 20) * 20),
            "name": "Years",
        },
        "animationDurationUpdate": 180,
        "series": [
            {
                "type": "bar",
                "name": name,
                "encode": {"x": "profit", "y": name},
                "barGap": "-100%",
                "itemStyle": {"opacity": 0.6, "borderRadius": 0},
                "markLine": {"symbol": "none", "silent": True, "data": [zero]}
                if name == "Your plan" and "0" in set(data["profit"])
                else {},
            }
            for name in years
        ],
    }


def price_bars(groups: pd.DataFrame) -> dict:
    """The average yearly price of each group that gets an increase, now and after."""
    data = groups[["who", "price_now", "new_price"]].round(0)
    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "valueFormatter": "TT$%,.0f"},
        "grid": {"left": 8, "right": 72, "top": 36, "bottom": 8},
        "dataset": {"source": data.astype({"who": str})},
        "xAxis": {"type": "value", "axisLabel": {"show": False}},
        "yAxis": {"type": "category", "inverse": True, "axisLabel": {"interval": 0}},
        "series": [
            {
                "type": "bar",
                "name": name,
                "encode": {"x": column, "y": "who"},
                "itemStyle": {"color": colour},
                "label": {"show": True, "position": "right", "formatter": "TT$%,.0f"},
            }
            for name, column, colour in (
                ("Average price now", "price_now", NEUTRAL),
                ("Average price in the plan", "new_price", GAIN),
            )
        ],
    }


def increase_bars(increases: pd.Series) -> dict:
    """The average increase of each cluster, in percent."""
    data = pd.DataFrame(
        {"cluster": increases.index, "increase": (100 * increases).round(1).to_numpy()}
    )
    return {
        "grid": {"left": 8, "right": 56, "top": 8, "bottom": 8},
        "dataset": {"source": data},
        "xAxis": {"type": "value", "axisLabel": {"show": False}},
        "yAxis": {"type": "category", "inverse": True, "axisLabel": {"interval": 0}},
        "series": [
            {
                "type": "bar",
                "name": "Average increase (%)",
                "encode": {"x": "increase", "y": "cluster"},
                "itemStyle": {"color": GAIN},
                "label": {"show": True, "position": "right", "formatter": "%+.1f"},
            }
        ],
    }


def trade_off_curve(curve: pd.DataFrame, keep: int) -> dict:
    """Best profit against the share of customers to keep, with the user's choice."""
    data = pd.DataFrame(
        {
            "keep": [f"{100 * x:.0f}" for x in curve["keep"]],
            "expected": (curve["profit"] / MILLION).round(1),
            "worse": (curve["profit_if_worse"] / MILLION).round(1),
        }
    )
    yours = float(data.loc[data["keep"] == str(keep), "expected"].iloc[0])
    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "valueFormatter": "%.1f"},
        "grid": {"left": 8, "right": 24, "top": 56, "bottom": 32},
        "dataset": {"source": data},
        "xAxis": {
            "type": "category",
            "name": "Keep at least this many customers in every 100",
            "nameLocation": "middle",
            "nameGap": 28,
        },
        "yAxis": {"type": "value", "name": "Profit (TT$ m)"},
        "series": [
            {
                "type": "line",
                "name": "Expected",
                "encode": {"x": "keep", "y": "expected"},
                "itemStyle": {"color": GAIN},
                "markPoint": {
                    "symbol": "circle",
                    "symbolSize": 16,
                    "data": [{"coord": [str(keep), yours]}],
                    "label": {
                        "show": True,
                        "position": "top",
                        "formatter": f"Your plan {yours:.1f}",
                    },
                },
            },
            {
                "type": "line",
                "name": "If more customers leave",
                "encode": {"x": "keep", "y": "worse"},
                "itemStyle": {"color": NEUTRAL},
                "lineStyle": {"type": "dashed"},
            },
        ],
    }


def tail_bars(years: pd.DataFrame, name: str, width: int = 5) -> dict:
    """How often each profit came up, with the worst 1 in 20 years in another colour.

    The axes are set by every column, so two of these charts can be compared.
    """
    low = width * np.floor(years.min().min() / width)
    high = width * np.ceil(years.max().max() / width)
    edges = np.arange(low, high + width, width)
    most = max(np.histogram(years[c], edges)[0].max() for c in years)
    profits = np.sort(years[name].to_numpy())
    worst = max(round(WORST * len(profits)), 1)
    data = pd.DataFrame(
        {
            "profit": [f"{x:.0f}" for x in edges[:-1]],
            "worst": np.histogram(profits[:worst], edges)[0],
            "others": np.histogram(profits[worst:], edges)[0],
        }
    )
    return {
        "legend": {"top": 0},
        "grid": {"left": 8, "right": 16, "top": 48, "bottom": 28},
        "tooltip": {"trigger": "axis"},
        "dataset": {"source": data},
        "xAxis": {
            "type": "category",
            "name": "Profit in the year (TT$ m)",
            "nameLocation": "middle",
            "nameGap": 28,
        },
        "yAxis": {
            "type": "value",
            "name": "Years",
            "max": int(np.ceil(most / 20) * 20),
        },
        "series": [
            {
                "type": "bar",
                "stack": "years",
                "name": label,
                "encode": {"x": "profit", "y": column},
                "itemStyle": {"color": colour, "borderRadius": 0},
            }
            for label, column, colour in (
                (f"Worst {worst} years", "worst", LOSS),
                ("Other years", "others", NEUTRAL),
            )
        ],
    }


def frontier_curve(line: pd.DataFrame, safety: int | None) -> dict:
    """The average year against the worst years, for each level of safety."""
    data = line.assign(bad=line["bad"].round(2), average=line["average"].round(2))
    first, last = data.iloc[0], data.iloc[-1]

    def room(column: str) -> dict:
        """Space around the line, so that no label sits on an axis."""
        low, high = data[column].min(), data[column].max()
        space = max(0.15 * (high - low), 0.1)
        return {
            "min": float(np.floor(10 * (low - space)) / 10),
            "max": float(np.ceil(10 * (high + space)) / 10),
        }

    marks = [(first, "Boldest", "top"), (last, "Safest", "right")]
    if safety is not None:
        nearest = data.loc[(data["safety"] - safety).abs().idxmin()]
        marks = [(nearest, "Yours", "bottom"), *marks]
    return {
        "tooltip": {"trigger": "item"},
        "grid": {"left": 8, "right": 72, "top": 48, "bottom": 32},
        "dataset": {"source": data},
        "xAxis": {
            "type": "value",
            **room("bad"),
            "name": "Average of the worst 1 in 20 years (TT$ m). Further right is safer",
            "nameLocation": "middle",
            "nameGap": 28,
        },
        "yAxis": {"type": "value", **room("average"), "name": "Average year (TT$ m)"},
        "series": [
            {
                "type": "line",
                "name": "Best plans",
                "encode": {"x": "bad", "y": "average", "tooltip": ["bad", "average"]},
                "symbolSize": 9,
                "itemStyle": {"color": GAIN},
                "markPoint": {
                    "symbol": "circle",
                    "symbolSize": 14,
                    "data": [
                        {
                            "coord": [float(point["bad"]), float(point["average"])],
                            "label": {
                                "show": True,
                                "position": where,
                                "formatter": label,
                            },
                        }
                        for point, label, where in marks
                    ],
                },
            }
        ],
    }


def method_bars(methods: pd.DataFrame) -> dict:
    """Two bars for each method: the average year, and the average of the worst years."""
    data = pd.DataFrame(
        {
            "method": methods["method"].str.replace(" (", "\n(", regex=False),
            "average": methods["average"].round(1),
            "bad": methods["bad"].round(1),
        }
    )
    return {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "valueFormatter": "%.1f"},
        "grid": {"left": 8, "right": 40, "top": 40, "bottom": 8},
        "dataset": {"source": data},
        "xAxis": {"type": "value"},
        "yAxis": {
            "type": "category",
            "inverse": True,
            "axisLine": {"onZero": False},
            "axisTick": {"show": False},
        },
        "series": [
            {
                "type": "bar",
                "name": name,
                "encode": {"x": column, "y": "method"},
                "itemStyle": {"color": colour},
                "label": {"show": True, "position": side},
            }
            for name, column, colour, side in (
                ("Average year", "average", GAIN, "right"),
                ("Average of the worst 50 years", "bad", LOSS, "left"),
            )
        ],
    }
