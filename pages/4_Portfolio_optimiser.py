"""Portfolio optimiser: who loses money, and what happens if we change their price?"""

from dataclasses import replace

import numpy as np
import pandas as pd
import streamlit as st

from coral_bay.app import queries
from coral_bay.risk.frequency import RISK_AGE, RISK_VALUE, TEST_YEAR
from coral_bay.risk.portfolio import (
    Assumptions,
    add_prices,
    fit_groups,
    group_table,
    set_prices,
)
from coral_bay.risk.scenarios import (
    Doubt,
    Market,
    add_other_policies,
    compare,
    is_protected,
    make_plan,
    outcome,
    renewal_list,
    simulate,
    standard_plans,
)
from coral_bay.risk.severity import fit_models, load_claims, load_vehicles

MILLION = 1e6

st.set_page_config(page_title="Portfolio optimiser", layout="wide")
st.title("Portfolio optimiser: motor")
st.caption(
    f"Based on the {TEST_YEAR} portfolio, using expected claims from the cost models. "
    "These are scenarios, not forecasts. All data is synthetic."
)

if not queries.warehouse_path().exists():
    st.error(
        "No warehouse found. Run `uv run python -m coral_bay.warehouse.build` first."
    )
    st.stop()


@st.cache_resource(ttl=3600, show_spinner="Training the models...")
def trained():
    vehicles = load_vehicles()
    past = vehicles[vehicles["year"] < TEST_YEAR]
    if past["claims"].sum() < 100 or not (vehicles["year"] == TEST_YEAR).any():
        return None
    models = fit_models(load_claims(), vehicles)
    now = vehicles[vehicles["year"] == TEST_YEAR]
    return vehicles, models, fit_groups(past), add_prices(now, models, Assumptions())


found = trained()
if found is None:
    st.warning(
        f"The models need motor claims from before {TEST_YEAR}, and {TEST_YEAR}."
    )
    st.stop()
vehicles, models, tree, priced = found


@st.cache_data(ttl=3600, max_entries=50, show_spinner=False)
def groups_for(expenses: float, profit: float) -> pd.DataFrame:
    return group_table(vehicles, tree, models, Assumptions(expenses, profit))


# --- Assumptions ---
with st.sidebar:
    st.header("Your assumptions")
    st.caption("None of these are in the data. Replace them with your own figures.")
    expenses = st.slider("Expenses (% of premium)", 5, 45, 25, key="expenses")
    target = st.slider("Target profit (% of premium)", 0, 20, 5, key="target")
    accept = st.slider(
        "Customers who accept a 10% increase (%)",
        0,
        100,
        90,
        key="accept",
        help="Bigger increases lose more. At 90%, a 20% increase keeps 81%.",
    )
    st.subheader("If things go wrong")
    adverse = st.slider(
        "Extra claims cost of those who accept (%)", 0, 50, 0, key="adverse"
    )
    shock = st.slider("All claims cost more (%)", 0, 30, 0, key="shock")
    fixed = st.slider(
        "Expenses that stay when customers leave (%)", 0, 100, 0, key="fixed"
    )

assume = Assumptions(expenses / 100, target / 100)
market = Market(accept / 100, adverse / 100, shock / 100, fixed / 100)
cars = set_prices(priced, assume)

# --- Who loses money ---
st.subheader("Who loses money?")
st.caption(
    f"A decision tree split all customers using only the years before {TEST_YEAR}. "
    "A group is marked only if it lost money both before and in that year."
)
groups = groups_for(assume.expenses, assume.profit)
st.table(
    pd.DataFrame(
        {
            "Group": (
                groups["who"].str[:1].str.upper() + groups["who"].str[1:]
            ).str.replace("$", "\\$", regex=False),
            "Premium (TT\\$ m)": (groups["premium"] / MILLION).map("{:.1f}".format),
            "Profit (TT\\$ m)": (groups["profit_now"] / MILLION).map("{:+.1f}".format),
            "Loss ratio before": groups["loss_ratio_before"].map("{:.2f}".format),
            f"Loss ratio {TEST_YEAR}": groups["loss_ratio_now"].map("{:.2f}".format),
            "Loses money in both": groups["loses_money"].map(
                {True: "**Yes**", False: "No"}
            ),
            "Price change for target": groups["price_change"].map("{:+.0%}".format),
            "Suggested action": groups["action"],
        }
    ).set_index("Group"),
    alt="Customer groups from highest to lowest past loss ratio, with a suggested action",
)

# --- Your plan ---
st.subheader("Build your plan")
left, middle, right = st.columns(3)
with left:
    who = st.segmented_control(
        "Move to the walk-away price",
        ["Risk group", "All loss-making", "Nobody"],
        default="Risk group",
        required=True,
        key="who",
        help="The price at which a customer reaches your target profit. "
        f"Risk group: under {RISK_AGE}, car worth TT\\${RISK_VALUE:,}+, in three regions.",
    )
with middle:
    cap = st.select_slider(
        "Largest increase allowed",
        ["10%", "25%", "50%", "100%", "No limit"],
        value="No limit",
        key="cap",
        disabled=who == "Nobody",
    )
with right:
    everyone = st.slider(
        "Increase for everyone (%)",
        0,
        20,
        0,
        key="everyone",
        help="Undoing the 10% cut from 2025 is an increase of about 11%.",
    )

limit = np.inf if cap == "No limit" else float(cap.rstrip("%")) / 100
settings = {
    "everyone": everyone / 100,
    "cap": 0.0 if who == "Nobody" else limit,
    "risk_group_only": who == "Risk group",
}
plan = make_plan(cars, **settings)
plans = standard_plans(cars)
today = outcome(cars, plans["Do nothing"], market, assume)
result = outcome(cars, plan, market, assume)
all_leave = outcome(cars, plan, replace(market, accept_10=0.0), assume)

with st.container(horizontal=True):
    st.metric("Profit today (TT$ m)", f"{today['profit'] / MILLION:,.1f}", border=True)
    st.metric(
        "Profit with your plan (TT$ m)",
        f"{result['profit'] / MILLION:,.1f}",
        border=True,
    )
    st.metric(
        "If nobody accepts (TT$ m)",
        f"{all_leave['profit'] / MILLION:,.1f}",
        border=True,
        help="Everyone who is offered an increase leaves.",
    )
    st.metric(
        "Customers kept (%)", f"{100 * result['customers_kept']:.1f}", border=True
    )

if (plan.change > 0).any():
    if is_protected(cars, plan, market, assume):
        st.success(
            "**Protected.** Only customers who are expected to lose money get an increase, so "
            "you are no worse off than today even if they all leave.",
            icon=":material/verified_user:",
        )
    else:
        st.warning(
            "**Not protected.** This plan could cost you money if customers leave, because it "
            "raises prices for profitable customers or leaves fixed expenses uncovered.",
            icon=":material/warning:",
        )

steps = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
curve = pd.DataFrame(
    {
        "accept": [str(s) for s in steps],
        "Your plan": [
            outcome(cars, plan, replace(market, accept_10=s / 100), assume)["profit"]
            for s in steps
        ],
        "Do nothing": today["profit"],
    }
)
curve[["Your plan", "Do nothing"]] = (
    curve[["Your plan", "Do nothing"]] / MILLION
).round(1)
table = compare(cars, plans | {"Your plan": plan}, market, assume)
bars = table[["plan", "profit"]].assign(profit=(table["profit"] / MILLION).round(1))

chart_left, chart_right = st.columns(2)
with chart_left:
    st.markdown("**Profit if fewer or more people accept (TT\\$ m)**")
    st.echarts_chart(
        {
            "legend": {"top": 0},
            "tooltip": {"trigger": "axis", "valueFormatter": "%.1f"},
            "grid": {"left": 8, "right": 16, "top": 40, "bottom": 32},
            "dataset": {"source": curve},
            "xAxis": {
                "type": "category",
                "name": "% who accept a 10% increase",
                "nameLocation": "middle",
                "nameGap": 28,
            },
            "yAxis": {"type": "value"},
            "series": [
                {
                    "type": "line",
                    "name": "Your plan",
                    "encode": {"x": "accept", "y": "Your plan"},
                },
                {
                    "type": "line",
                    "name": "Do nothing",
                    "encode": {"x": "accept", "y": "Do nothing"},
                    "lineStyle": {"type": "dashed"},
                },
            ],
        },
        height=360,
        key="curve",
        alt=f"Your plan makes TT${curve['Your plan'].iloc[0]} million if nobody accepts and "
        f"TT${curve['Your plan'].iloc[-1]} million if everyone does; doing nothing makes "
        f"TT${curve['Do nothing'].iloc[0]} million",
    )
with chart_right:
    st.markdown("**Your plan against the standard plans (TT\\$ m)**")
    st.echarts_chart(
        {
            "tooltip": {"valueFormatter": "%.1f"},
            "grid": {"left": 8, "right": 40, "top": 8, "bottom": 8},
            "dataset": {"source": bars},
            "xAxis": {"type": "value", "axisLabel": {"show": False}},
            "yAxis": {
                "type": "category",
                "inverse": True,
                "axisLine": {"onZero": False},
            },
            "series": [
                {
                    "type": "bar",
                    "name": "Profit",
                    "encode": {"x": "profit", "y": "plan"},
                    "label": {"show": True, "position": "right"},
                }
            ],
        },
        height=360,
        key="plans",
        alt=f"Expected profit by plan. The highest is {bars.loc[bars['profit'].idxmax(), 'plan']}",
    )

with st.expander("All plans in detail"):
    st.dataframe(
        table.assign(
            premium=table["premium"] / MILLION,
            claims=table["claims"] / MILLION,
            profit=table["profit"] / MILLION,
            customers_kept=100 * table["customers_kept"],
        ),
        hide_index=True,
        column_config={
            "plan": "Plan",
            "premium": st.column_config.NumberColumn("Premium (TT$ m)", format="%.1f"),
            "claims": st.column_config.NumberColumn("Claims (TT$ m)", format="%.1f"),
            "loss_ratio": st.column_config.NumberColumn("Loss ratio", format="%.2f"),
            "profit": st.column_config.NumberColumn("Profit (TT$ m)", format="%.1f"),
            "customers_kept": st.column_config.NumberColumn(
                "Customers kept (%)", format="%.1f"
            ),
        },
        alt="Premium, claims, loss ratio, profit and customers kept for every plan",
    )

# --- Monte Carlo simulation ---
st.subheader("How sure can we be? Monte Carlo simulation")
st.caption(
    "Imagines next year 1,000 times. Each time, accidents and customer decisions are random, "
    "and our own estimates turn out to be wrong by a random amount."
)
doubt = Doubt()
with st.expander("How wrong could our estimates be?"):
    st.markdown(
        f"""These sizes are assumptions, not facts from the data.

- **Customers who accept a 10% increase:** up to {100 * doubt.accept:.0f} points more or fewer than your setting.
- **Claims cost of all cars:** usually within {100 * doubt.claims:.0f}% of the estimate, sometimes further.
- **Claims cost of the risk group:** a further error of about the same size.
- **Customers who accept an increase:** up to {100 * doubt.adverse:.0f}% more costly than your setting.

Your expense and target profit settings stay fixed."""
    )
if st.button("Imagine 1,000 years", key="simulate"):
    pair = {"Your plan": plan, "Do nothing": plans["Do nothing"]}
    with st.spinner("Simulating..."):
        years = (
            simulate(cars, pair, models, market, assume, years=1000, doubt=doubt)
            / MILLION
        )
    wins = (years > 0).sum()
    better = (years["Your plan"] > years["Do nothing"]).sum()
    st.markdown(
        f"Out of 1,000 imagined years, **your plan makes a profit in {wins['Your plan']:,}**. "
        f"Doing nothing makes a profit in {wins['Do nothing']:,}. "
        f"Your plan does better than doing nothing in **{better:,}**."
    )
    width = 10
    low = np.floor(years / width).astype(int) * width
    starts = range(low.min().min(), low.max().max() + width, width)
    counts = pd.DataFrame({name: low[name].value_counts() for name in pair})
    counts = counts.reindex(starts, fill_value=0).fillna(0).astype(int)
    counts.insert(0, "profit", [f"{a} to {a + width}" for a in starts])
    st.markdown("**Number of imagined years, by motor profit (TT\\$ m)**")
    st.echarts_chart(
        {
            "legend": {"top": 0},
            "tooltip": {"trigger": "axis"},
            "grid": {"left": 8, "right": 16, "top": 40, "bottom": 32},
            "dataset": {"source": counts},
            "xAxis": {
                "type": "category",
                "name": "Profit in the year (TT$ m)",
                "nameLocation": "middle",
                "nameGap": 28,
            },
            "yAxis": {"type": "value"},
            "series": [
                {"type": "bar", "name": name, "encode": {"x": "profit", "y": name}}
                for name in pair
            ],
        },
        height=340,
        key="years",
        alt=f"Your plan makes a profit in {wins['Your plan']} of 1,000 imagined years; "
        f"doing nothing does in {wins['Do nothing']}",
    )
    st.dataframe(
        pd.DataFrame(
            {
                "plan": list(pair),
                "average": years.mean().to_numpy(),
                "bad": years.quantile(0.05).to_numpy(),
                "good": years.quantile(0.95).to_numpy(),
                "chance": 100 * (years > 0).mean().to_numpy(),
            }
        ),
        hide_index=True,
        column_config={
            "plan": "Plan",
            "average": st.column_config.NumberColumn("Average (TT$ m)", format="%.1f"),
            "bad": st.column_config.NumberColumn(
                "Bad year, 1 in 20 (TT$ m)", format="%.1f"
            ),
            "good": st.column_config.NumberColumn(
                "Good year, 1 in 20 (TT$ m)", format="%.1f"
            ),
            "chance": st.column_config.NumberColumn(
                "Chance of a profit (%)", format="%.0f"
            ),
        },
        alt="Average, bad and good year profit for your plan and for doing nothing",
    )

# --- Action list ---
st.subheader("Action list")
st.caption(
    "Cars on active policies whose price your plan would change, priced for their next full year. "
    "Drivers are a year older by then, so some leave the risk group."
)
actions = add_other_policies(renewal_list(vehicles, models, assume, **settings))
has_other = actions["other_policies"] != "none"
st.markdown(
    f"**{len(actions):,} cars** on {actions['policy_id'].nunique():,} policies would get a "
    f"new price. For **{has_other.sum():,}** of them, the customer also has an active home or "
    "commercial policy: call these customers first."
)
if len(actions):
    only_other = st.toggle("Show only customers with other policies", key="only_other")
    shown = actions[has_other] if only_other else actions
    st.dataframe(
        shown.head(100),
        hide_index=True,
        column_config={
            "policy_id": "Policy",
            "vehicle_id": "Vehicle",
            "region": "Region",
            "age_at_renewal": "Age at renewal",
            "car_value": st.column_config.NumberColumn("Car value", format="%,.0f"),
            "risk_group": "Risk group",
            "price_now": st.column_config.NumberColumn("Price now", format="%,.0f"),
            "expected_claims_cost": st.column_config.NumberColumn(
                "Expected claims", format="%,.0f"
            ),
            "new_price": st.column_config.NumberColumn("New price", format="%,.0f"),
            "change_percent": st.column_config.NumberColumn("Change", format="%+.1f%%"),
            "other_policies": "Other policies",
        },
        alt="The cars with the largest price changes, and what else each customer holds",
    )
    st.caption(
        f"Showing {min(len(shown), 100):,} of {len(actions):,} cars, largest changes first. "
        "The download has all of them."
    )
    st.download_button(
        "Download the full list (CSV)",
        actions.to_csv(index=False),
        "action_list.csv",
        "text/csv",
        icon=":material/download:",
        on_click="ignore",
    )
st.info(
    "Before acting: check the assumptions, and have legal review any pricing by age or "
    "region. A customer who leaves may take their other policies too, and the profit figures "
    "on this page do not count that."
)
