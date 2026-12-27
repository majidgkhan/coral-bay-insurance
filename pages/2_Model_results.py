"""Model results: how well each model predicts motor claims, and the group they missed."""

import streamlit as st

from coral_bay.app import queries
from coral_bay.risk.boosting import (
    compare_models,
    lift_table,
    model_summary,
    worst_groups,
)
from coral_bay.risk.frequency import (
    RISK_AGE,
    RISK_REGIONS,
    RISK_VALUE,
    TEST_YEAR,
    load_table,
)
from coral_bay.risk.history import cause_rates, risk_group_history
from coral_bay.risk.severity import (
    load_claims,
    load_vehicles,
    price_check,
    severity_check,
)

st.set_page_config(page_title="Model results", layout="wide")
st.title("Model results: motor claims")
st.caption(
    f"Models learn from the years before {TEST_YEAR} and are scored on {TEST_YEAR}. "
    "All data is synthetic."
)

if not queries.warehouse_path().exists():
    st.error(
        "No warehouse found. Run `uv run python -m coral_bay.warehouse.build` first."
    )
    st.stop()


@st.cache_data(ttl=3600, show_spinner="Training the models (about 15 seconds)...")
def results():
    table = load_table()
    if not {TEST_YEAR - 2, TEST_YEAR - 1, TEST_YEAR} <= set(table["year"]):
        return None  # two years to learn from and one to test on are needed
    claims, vehicles = load_claims(), load_vehicles()
    return (
        *compare_models(table),
        risk_group_history(),
        cause_rates(claims, vehicles),
        severity_check(claims),
        price_check(claims, vehicles),
    )


found = results()
if found is None:
    st.warning(
        f"The models need motor data for {TEST_YEAR - 2}, {TEST_YEAR - 1} and {TEST_YEAR}."
    )
    st.stop()

test, expected, chosen, history, causes, (cost_errors, costs), prices = found
summary = model_summary(test, expected)
actual = int(test.loc[test["risk_group"] == 1, "claims"].sum())
claims_for = summary.set_index("model")["risk_group_claims"]
group = history[history["risk_group"] == 1].set_index("year")
others = history[history["risk_group"] == 0].set_index("year")

# --- The finding ---
st.subheader("The group the first model missed")
st.markdown(
    f"**Drivers under {RISK_AGE}, with cars worth TT\\${RISK_VALUE:,} or more, in "
    f"{', '.join(RISK_REGIONS[:-1])} and {RISK_REGIONS[-1]}.**"
)
with st.container(horizontal=True):
    st.metric(f"Actual claims, {TEST_YEAR}", f"{actual:,}", border=True)
    st.metric("Expected by the first GLM", f"{claims_for['GLM']:,.0f}", border=True)
    st.metric(
        "Expected by GLM + risk group",
        f"{claims_for['GLM + risk group']:,.0f}",
        border=True,
    )
    st.metric(
        f"Loss ratio, {TEST_YEAR} (%)",
        f"{group['loss_ratio'].get(TEST_YEAR, float('nan')) * 100:.0f}",
        border=True,
        help="Claims cost divided by premium. Above 100 means claims cost more than premium.",
    )

left, right = st.columns(2)
with left:
    st.markdown(f"**Expected claims for this group, {TEST_YEAR}**")
    st.echarts_chart(
        {
            "tooltip": {"valueFormatter": "%,d"},
            "grid": {"left": 8, "right": 48, "top": 8, "bottom": 32},
            "dataset": {"source": summary[["model", "risk_group_claims"]].round(0)},
            # Every bar carries its number, so the axis needs none
            "xAxis": {"type": "value", "axisLabel": {"show": False}},
            "yAxis": {"type": "category", "inverse": True},
            "series": [
                {
                    "type": "bar",
                    "name": "Expected claims",
                    "encode": {"x": "risk_group_claims", "y": "model"},
                    "label": {"show": True, "position": "insideRight"},
                    "markLine": {
                        "symbol": "none",
                        "label": {"formatter": f"Actual: {actual}"},
                        "data": [{"xAxis": actual}],
                    },
                }
            ],
        },
        height=320,
        key="group_claims",
        alt=f"The risk group had {actual} claims. The first GLM expected "
        f"{claims_for['GLM']:.0f} and GLM + risk group {claims_for['GLM + risk group']:.0f}.",
    )
with right:
    st.markdown("**Loss ratio by year (%)**")
    loss = (100 * group[["loss_ratio"]]).rename(columns={"loss_ratio": "Risk group"})
    loss["All other motor"] = 100 * others["loss_ratio"]
    loss = loss.round(0).reset_index().astype({"year": str})
    st.echarts_chart(
        {
            "legend": {"top": 0},
            "tooltip": {"trigger": "axis", "valueFormatter": "%d%%"},
            "grid": {"left": 8, "right": 8, "top": 40, "bottom": 8},
            "dataset": {"source": loss},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value"},
            "series": [
                {
                    "type": "bar",
                    "name": name,
                    "encode": {"x": "year", "y": name},
                    "label": {"show": True, "position": "top"},
                }
                for name in ["Risk group", "All other motor"]
            ],
        },
        height=320,
        key="loss_ratio",
        alt="Loss ratio by year for the risk group compared with all other motor business",
    )

st.markdown("**How the group changed**")
st.dataframe(
    group.reset_index()[["year", "exposure", "claims", "claims_per_100"]],
    hide_index=True,
    column_config={
        "year": st.column_config.NumberColumn("Year", format="%d"),
        "exposure": st.column_config.NumberColumn("Vehicle-years", format="%,.0f"),
        "claims": st.column_config.NumberColumn("Claims", format="%,d"),
        "claims_per_100": st.column_config.NumberColumn(
            "Claims per 100 vehicle-years", format="%.1f"
        ),
    },
    alt="Size and claim rate of the risk group in each year",
)

st.markdown("**What kind of claims do they have?**")
st.caption(
    f"Claims per 100 vehicle-years, {TEST_YEAR - 2} to {TEST_YEAR}. Both groups are under "
    f"{RISK_AGE} with cars worth TT\\${RISK_VALUE:,} or more, but in different regions."
)
cause_data = causes.assign(cause=causes["cause"].str.capitalize()).round(1)
cause_data = cause_data.rename(
    columns={
        "risk_group": "Risk group",
        "similar_drivers": "Similar drivers, other regions",
    }
)
biggest = cause_data.iloc[0]
st.echarts_chart(
    {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "valueFormatter": "%.1f"},
        "grid": {"left": 8, "right": 8, "top": 40, "bottom": 8},
        "dataset": {"source": cause_data},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value"},
        "series": [
            {
                "type": "bar",
                "name": name,
                "encode": {"x": "cause", "y": name},
                "label": {"show": True, "position": "top"},
            }
            for name in ["Risk group", "Similar drivers, other regions"]
        ],
    },
    height=320,
    key="causes",
    alt=f"{biggest['cause']} is the most common claim in the risk group: "
    f"{biggest['Risk group']} per 100 vehicle-years, against "
    f"{biggest['Similar drivers, other regions']} for similar drivers in other regions",
)

# --- The cost of a claim ---
st.subheader("Severity model: how much does a claim cost?")
error_before, error_after = cost_errors.values()
st.caption(
    f"Average cost per claim in {TEST_YEAR}, leaving out declined claims. The severity "
    f"model's error is {error_after:.2f}, against {error_before:.2f} when every claim is "
    "given the same cost (lower is better)."
)
st.dataframe(
    costs.assign(
        who=costs["risk_group"].map({1: "Risk group", 0: "All other motor"})
    ).sort_values("risk_group", ascending=False)[
        ["who", "claims", "actual", "expected"]
    ],
    hide_index=True,
    column_config={
        "who": "Group",
        "claims": st.column_config.NumberColumn("Claims with a cost", format="%,d"),
        "actual": st.column_config.NumberColumn("Actual (TT$)", format="%,.0f"),
        "expected": st.column_config.NumberColumn("Expected (TT$)", format="%,.0f"),
    },
    alt="Actual and expected average cost per claim, for the risk group and all other motor",
)

# --- The price ---
st.subheader("Does the price cover the claims?")
st.caption(
    "Expected claims cost, also called the pure premium, is claims per year x cost per "
    "claim. It leaves out expenses and profit."
)
price = prices.assign(
    who=prices["risk_group"].map({1: "Risk group", 0: "All other motor"})
).sort_values("risk_group", ascending=False)
price = price.rename(
    columns={"pure_premium": "Expected claims cost", "premium_per_year": "Premium paid"}
)
per_car = price[["who", "Expected claims cost", "Premium paid"]].round(0)
by_group = price.set_index("risk_group")
if 1 in by_group.index and 0 in by_group.index:
    ratio = by_group["expected_loss_ratio"]
    st.markdown(
        f"For the risk group, expected claims cost is **{ratio[1]:.2f} times** the premium. "
        f"For all other motor it is {ratio[0]:.2f} times. To match, the risk group's "
        f"premium would need to be about **{ratio[1] / ratio[0]:.1f} times** what it is now."
    )
st.markdown(f"**Per car, per year, {TEST_YEAR} (TT\\$)**")
st.echarts_chart(
    {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "valueFormatter": "%,d"},
        "grid": {"left": 8, "right": 8, "top": 40, "bottom": 8},
        "dataset": {"source": per_car},
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "axisLabel": {"formatter": "%,d"}},
        "series": [
            {
                "type": "bar",
                "name": name,
                "encode": {"x": "who", "y": name},
                "label": {"show": True, "position": "top", "formatter": "%,d"},
            }
            for name in ["Expected claims cost", "Premium paid"]
        ],
    },
    height=320,
    key="price",
    alt="Per car, per year: "
    + "; ".join(
        f"{r.who} expected cost {r[2]:,.0f}, premium {r[3]:,.0f}"
        for r in per_car.itertuples()
    ),
)
st.info(
    "This is a signal to review the price, not a final price. Some claims are still open, "
    "and the model does not allow for rising claim costs."
)

# --- The models ---
st.subheader("Which model predicts best?")
st.dataframe(
    summary[["model", "error"]].sort_values("error"),
    hide_index=True,
    column_config={
        "model": "Model",
        "error": st.column_config.NumberColumn(
            "Error (lower is better)",
            format="%.5f",
            help="Average Poisson deviance: how far predictions are from the real counts.",
        ),
    },
    alt="Models from lowest to highest error on the test year",
)
st.info(
    f"The risk group was found partly by looking at {TEST_YEAR} data, so the score of "
    "GLM + risk group is a little flattering. New data would be the real proof."
)

st.subheader("Does the model rank risk correctly?")
st.caption(
    "Cars are sorted from lowest to highest predicted risk, then cut into 10 equal bands. "
    "In a good model, the two lines rise together."
)
choices = [m for m in expected.columns if m != "Same rate for everyone"]
model = st.segmented_control(
    "Model", choices, default="GLM + risk group", required=True, key="lift_model"
)
lift = lift_table(test, expected[model])
lift = lift.assign(
    band=lift["band"].astype(str),
    Actual=(100 * lift["actual_rate"]).round(1),
    Expected=(100 * lift["expected_rate"]).round(1),
)[["band", "Actual", "Expected"]]
top = lift.iloc[-1]
st.echarts_chart(
    {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "valueFormatter": "%.1f"},
        "grid": {"left": 40, "right": 16, "top": 56, "bottom": 40},
        "dataset": {"source": lift},
        "xAxis": {
            "type": "category",
            "name": "Risk band (10 = highest)",
            "nameLocation": "middle",
            "nameGap": 28,
        },
        "yAxis": {"type": "value", "name": "Claims per 100 vehicle-years"},
        "series": [
            {"type": "line", "name": "Actual", "encode": {"x": "band", "y": "Actual"}},
            {
                "type": "line",
                "name": "Expected",
                "encode": {"x": "band", "y": "Expected"},
                "lineStyle": {"type": "dashed"},
            },
        ],
    },
    height=360,
    key="lift",
    alt=f"{model}: in the highest risk band, {top['Actual']} actual claims per 100 "
    f"vehicle-years against {top['Expected']} expected",
)

with st.expander("Groups the first GLM underestimates most"):
    st.caption("Actual claims divided by expected claims. 1.00 is a perfect match.")
    st.dataframe(
        worst_groups(test, expected).round(2),
        hide_index=True,
        alt="Actual divided by expected claims for the ten worst groups, by model",
    )
with st.expander("LightGBM settings"):
    st.caption(f"Chosen on {TEST_YEAR - 1} data, never on {TEST_YEAR}.")
    st.json(chosen)
