"""Portfolio optimiser: choose customer clusters, and see what a plan does to profit."""

from dataclasses import astuple, replace
from functools import partial

import numpy as np
import pandas as pd
import streamlit as st

from coral_bay.app import queries
from coral_bay.risk import statement
from coral_bay.risk.frequency import RISK_AGE, RISK_VALUE, TEST_YEAR
from coral_bay.risk.portfolio import (
    CLUSTER_BY,
    RISK_CLUSTER,
    Assumptions,
    add_prices,
    cluster_names,
    cluster_table,
    set_prices,
)
from coral_bay.risk.scenarios import (
    Doubt,
    Market,
    Plan,
    add_other_policies,
    bell_curves,
    cluster_plan,
    compare,
    is_protected,
    outcome,
    renewal_list,
    simulate,
    standard_plans,
)
from coral_bay.risk.severity import fit_models, load_claims, load_vehicles

MILLION = 1e6
GAIN, LOSS, TOTAL = "#0068c9", "#d1493f", "#7d8492"
TABS = ["Choose clusters", "Financial statement", "Risk", "Action list"]

st.set_page_config(page_title="Portfolio optimiser", layout="wide")
st.title("Portfolio optimiser: motor")
st.caption(
    "Choose what to do with each cluster of customers, and see the effect on profit. "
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
    return vehicles, models, add_prices(now, models, Assumptions())


found = trained()
if found is None:
    st.warning(
        f"The models need motor claims from before {TEST_YEAR}, and {TEST_YEAR}."
    )
    st.stop()
vehicles, models, priced = found


@st.cache_data(ttl=3600, max_entries=30, show_spinner="Imagining 1,000 years...")
def imagined_years(
    change: np.ndarray, removed: np.ndarray, market: tuple, assume: tuple
) -> pd.DataFrame:
    """Profit in TT$ m in 1,000 imagined years, for the plan and for doing nothing."""
    nothing = Plan(np.zeros(len(change)), np.zeros(len(change), bool))
    pair = {"Your plan": Plan(change, removed), "Do nothing": nothing}
    return (
        simulate(
            priced,
            pair,
            models,
            Market(*market),
            Assumptions(*assume),
            years=1000,
            doubt=Doubt(),
        )
        / MILLION
    )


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

headline = st.container()  # filled in below, once the plan is known
choose, money, risk, action = st.tabs(TABS, key="view", on_change="rerun")

# --- Choose clusters ---
with choose:
    by = st.segmented_control(
        "Group customers by",
        CLUSTER_BY,
        default="Region",
        required=True,
        key="by",
        help="Region clusters are the most reliable: those that made money before "
        f"{TEST_YEAR} mostly did so again. Age and car value clusters change more.",
    )
    clusters = cluster_table(vehicles, cluster_names(vehicles, by), assume)
    good, mixed, bad = (
        clusters.loc[clusters["status"] == s, "cluster"].tolist()
        for s in ("Profitable", "Mixed", "Loss-making")
    )
    st.markdown(
        f"**{len(good)} clusters are profitable**, {len(mixed)} are mixed and {len(bad)} "
        f"{'loses' if len(bad) == 1 else 'lose'} money. Profitable means it made money both "
        f"before {TEST_YEAR} and in {TEST_YEAR}, because one good year can be luck."
    )
    st.caption(
        f"Risk group: under {RISK_AGE}, car worth TT\\${RISK_VALUE:,} or more, in three "
        "regions. It is always shown on its own."
        + (
            " Car values: low is under TT\\$150,000, mid is up to TT\\$250,000, and high is "
            "TT\\$250,000 or more."
            if by == "Age and car value"
            else ""
        )
    )
    chart = pd.DataFrame(
        {
            "cluster": clusters["cluster"]
            + " ("
            + clusters["status"].str.lower()
            + ")",
            "profit": (clusters["profit"] / MILLION).round(1),
            "before": (100 * clusters["margin_before"]).round(0),
            "now": (100 * clusters["margin"]).round(0),
        }
    )
    chart["gain"] = chart["profit"].where(chart["profit"] >= 0)
    chart["loss"] = chart["profit"].where(chart["profit"] < 0)
    tall = 90 + 30 * len(chart)
    left, right = st.columns(2)
    with left:
        st.markdown(f"**Actual profit in {TEST_YEAR} (TT\\$ m)**")
        st.echarts_chart(
            {
                "legend": {"top": 0},
                "tooltip": {"valueFormatter": "%.1f"},
                "grid": {"left": 8, "right": 40, "top": 36, "bottom": 8},
                "dataset": {"source": chart[["cluster", "gain", "loss"]]},
                "xAxis": {"type": "value", "axisLabel": {"show": False}},
                "yAxis": {
                    "type": "category",
                    "inverse": True,
                    "axisLine": {"onZero": False},
                    "axisLabel": {"interval": 0},
                },
                "series": [
                    {
                        "type": "bar",
                        "name": name,
                        "stack": "profit",
                        "encode": {"x": column, "y": "cluster"},
                        "itemStyle": {"color": color},
                        "label": {
                            "show": True,
                            "position": "right",
                            "formatter": "%+.1f",
                        },
                    }
                    for name, column, color in (
                        ("Made money", "gain", GAIN),
                        ("Lost money", "loss", LOSS),
                    )
                ],
            },
            height=tall,
            key=f"profit_{by}",
            alt=f"Actual profit by cluster. The best is {clusters['cluster'].iloc[0]} and "
            f"the worst is {clusters['cluster'].iloc[-1]}",
        )
    with right:
        st.markdown("**Profit for every TT\\$100 of premium (TT\\$)**")
        st.echarts_chart(
            {
                "legend": {"top": 0},
                "tooltip": {"trigger": "axis", "valueFormatter": "%.0f"},
                "grid": {"left": 8, "right": 24, "top": 36, "bottom": 8},
                "dataset": {"source": chart[["cluster", "before", "now"]]},
                "xAxis": {"type": "value"},
                "yAxis": {
                    "type": "category",
                    "inverse": True,
                    "axisLine": {"onZero": False},
                    "axisLabel": {"interval": 0},
                },
                "series": [
                    {
                        "type": "bar",
                        "name": name,
                        "encode": {"x": column, "y": "cluster"},
                    }
                    for name, column in (
                        (str(TEST_YEAR), "now"),
                        (f"Before {TEST_YEAR}", "before"),
                    )
                ],
            },
            height=tall,
            key=f"margin_{by}",
            alt=f"Profit margin by cluster, {TEST_YEAR} against earlier years",
        )

    st.subheader("What do you want to do with them?")
    st.caption("Clusters you do not choose keep their price.")
    options = clusters["cluster"].tolist()
    a, b, c = st.columns(3)
    with a:
        walk_away = st.multiselect(
            "Move to the walk-away price",
            options,
            default=[RISK_CLUSTER] if RISK_CLUSTER in options else [],
            key=f"walk_{by}",
            help="The price at which a customer reaches your target profit. Only cars "
            "that are expected to lose money get it.",
        )
        cap = st.select_slider(
            "Largest increase allowed",
            ["10%", "25%", "50%", "100%", "No limit"],
            value="No limit",
            key="cap",
            disabled=not walk_away,
        )
    with b:
        rise = st.multiselect("Raise the price", options, key=f"rise_{by}")
        rise_by = st.slider(
            "Raise it by (%)", 1, 50, 5, key="rise_by", disabled=not rise
        )
    with c:
        stop = st.multiselect("Stop insuring", options, key=f"stop_{by}")
        everyone = st.slider(
            "Increase for everyone (%)",
            0,
            20,
            0,
            key="everyone",
            help="Undoing the 10% cut from 2025 is an increase of about 11%.",
        )


def planner(rows: pd.DataFrame) -> Plan:
    return cluster_plan(
        rows,
        cluster_names(rows, by),
        walk_away,
        stop,
        rise,
        rise_by / 100,
        everyone / 100,
        np.inf if cap == "No limit" else float(cap.rstrip("%")) / 100,
    )


plan = planner(cars)
plans = standard_plans(cars)
result_of = partial(outcome, cars, market=market, assume=assume)
today, result = result_of(plans["Do nothing"]), result_of(plan)
all_leave = outcome(cars, plan, replace(market, accept_10=0.0), assume)

# --- Headline ---
with headline:
    with st.container(horizontal=True):
        for label, value, text in (
            ("Expected profit, no change (TT$ m)", today["profit"] / MILLION, None),
            ("Expected profit, your plan (TT$ m)", result["profit"] / MILLION, None),
            (
                "If nobody accepts (TT$ m)",
                all_leave["profit"] / MILLION,
                "Everyone who is offered an increase leaves.",
            ),
            ("Customers kept (%)", 100 * result["customers_kept"], None),
        ):
            st.metric(label, f"{value:,.1f}", border=True, help=text)
    if (plan.change > 0).any() or plan.removed.any():
        if is_protected(cars, plan, market, assume):
            st.success(
                "Your plan only touches customers who are expected to lose money, so you are "
                "no worse off than today even if they all leave.",
                title="Protected",
                icon=":material/verified_user:",
            )
        else:
            st.warning(
                "Your plan could cost you money, because it touches customers who are "
                "expected to be profitable or leaves fixed expenses uncovered.",
                title="Not protected",
                icon=":material/warning:",
            )

# --- Financial statement ---
if money.open:
    with money:
        years = sorted(vehicles["year"].unique())
        columns = {
            f"{y} actual": statement.actual(vehicles, y, market, assume) for y in years
        }
        columns["No change (expected)"] = statement.expected(
            cars, plans["Do nothing"], market, assume
        )
        columns["Your plan (expected)"] = statement.expected(cars, plan, market, assume)
        sheet = pd.DataFrame(columns)
        sheet["Difference"] = (
            sheet["Your plan (expected)"] - sheet["No change (expected)"]
        )

        st.subheader("Motor underwriting statement")
        st.caption(
            "Money in TT\\$ m unless shown per car. Brackets mean a cost, a loss or a fall. "
            f"Expenses are your assumption of {expenses}% of premium in every year. "
            "Reinsurance, investment income and tax are not in the data, so they are left out."
        )

        def show(line: str, x: float, column: str) -> str:
            if pd.isna(x):
                return "–"
            if line.endswith("ratio"):
                text = f"{100 * abs(x):.1f}" + (
                    " pts" if column == "Difference" else "%"
                )
            elif "per car" in line or line.startswith("Cars"):
                text = f"{abs(x):,.0f}"
            else:
                x = x / MILLION
                text = f"{abs(x):,.1f}"
            zero = not any(d in text for d in "123456789")
            return f"({text})" if x < 0 and not zero else text

        shown = pd.DataFrame(
            {
                name: [show(line, x, name) for line, x in sheet[name].items()]
                for name in sheet
            },
            index=sheet.index,
        )
        for line in ("Margin after claims", "Underwriting result", "Combined ratio"):
            shown.loc[line] = "**" + shown.loc[line] + "**"
        st.table(
            shown.rename(
                index=lambda i: f"**{i}**" if "**" in shown.loc[i].iloc[0] else i
            ),
            alt="Premium, claims, expenses, underwriting result and ratios: actual years, "
            "expected without change, and expected under your plan",
        )
        combined = sheet.loc["Combined ratio", "Your plan (expected)"]
        if pd.notna(combined):
            st.markdown(
                f"**How to read it:** with your plan, every TT\\$100 of premium costs "
                f"TT\\${100 * combined:.0f} in claims and expenses. That is the combined ratio: "
                "below 100% is a profit, above 100% is a loss."
            )
        st.download_button(
            "Download the statement (CSV)",
            sheet.rename_axis("line").to_csv(),
            "motor_statement.csv",
            "text/csv",
            icon=":material/download:",
            on_click="ignore",
        )

        st.subheader("Where does the change in profit come from?")
        steps = statement.bridge(cars, plan, market, assume)
        flow = steps[["step"]].assign(base=(steps["low"] / MILLION).round(2))
        height = ((steps["high"] - steps["low"]) / MILLION).round(2)
        ends = steps["step"].isin(["Do nothing", "Your plan"])
        flow["Total"] = height.where(ends, 0.0)
        flow["Adds to profit"] = height.where(~ends & (steps["amount"] >= 0), 0.0)
        flow["Takes from profit"] = height.where(~ends & (steps["amount"] < 0), 0.0)
        flow["step"] += [f"\n{x / MILLION:+,.1f}" for x in steps["amount"]]
        floating = {"type": "bar", "stack": "flow", "stackStrategy": "all"}
        st.echarts_chart(
            {
                "legend": {
                    "top": 0,
                    "data": ["Total", "Adds to profit", "Takes from profit"],
                },
                "grid": {"left": 8, "right": 16, "top": 40, "bottom": 8},
                "dataset": {"source": flow},
                "xAxis": {
                    "type": "category",
                    "axisLine": {"onZero": False},
                    "axisLabel": {"interval": 0},
                },
                "yAxis": {"type": "value", "name": "TT$ m"},
                "series": [
                    floating
                    | {
                        "name": "base",
                        "encode": {"x": "step", "y": "base"},
                        "itemStyle": {"color": "transparent"},
                        "silent": True,
                    },
                    *(
                        floating
                        | {
                            "name": name,
                            "encode": {"x": "step", "y": name},
                            "itemStyle": {"color": color, "borderRadius": 0},
                        }
                        for name, color in (
                            ("Total", TOTAL),
                            ("Adds to profit", GAIN),
                            ("Takes from profit", LOSS),
                        )
                    ),
                ],
            },
            height=380,
            key="bridge",
            alt="Steps from expected profit without change to expected profit with your plan: "
            + ", ".join(
                f"{s} {x / MILLION:+.1f}"
                for s, x in zip(steps["step"], steps["amount"], strict=True)
            ),
        )

# --- Risk ---
if risk.open:
    with risk:
        st.subheader("1,000 imagined years")
        years = imagined_years(
            plan.change, plan.removed, astuple(market), astuple(assume)
        )
        wins = (years > 0).sum()
        better = (years["Your plan"] > years["Do nothing"]).sum()
        st.markdown(
            f"Out of 1,000 imagined years, **your plan makes a profit in {wins['Your plan']:,}**. "
            f"Doing nothing makes a profit in {wins['Do nothing']:,}. "
            f"Your plan does better than doing nothing in **{better:,}**."
        )
        bells = bell_curves(years)
        top = bells[["Your plan", "Do nothing"]].max().max()
        bells = bells.round({"profit": 2})
        marks = {
            "Your plan": years["Your plan"].mean(),
            "Do nothing": years["Do nothing"].mean(),
        }
        st.markdown("**How likely is each profit? (TT\\$ m)**")
        st.echarts_chart(
            {
                "legend": {"top": 0},
                "grid": {"left": 16, "right": 16, "top": 64, "bottom": 32},
                "dataset": {"source": bells},
                "xAxis": {
                    "type": "value",
                    "min": float(np.floor(bells["profit"].min() / 20) * 20),
                    "max": float(np.ceil(bells["profit"].max() / 20) * 20),
                    "interval": 20,
                    "name": "Profit in the year (TT$ m)",
                    "nameLocation": "middle",
                    "nameGap": 28,
                    "splitLine": {"show": False},
                },
                "yAxis": {"type": "value", "show": False, "max": float(top * 1.05)},
                "series": [
                    {
                        "type": "line",
                        "name": name,
                        "showSymbol": False,
                        "encode": {"x": "profit", "y": name},
                        "areaStyle": {"opacity": 0.25},
                        "markLine": {
                            "symbol": "none",
                            "silent": True,
                            "data": [
                                {
                                    "xAxis": round(float(average), 1),
                                    "label": {"formatter": f"Average {average:+.1f}"},
                                }
                            ]
                            + (
                                [
                                    {
                                        "xAxis": 0,
                                        "lineStyle": {"type": "solid"},
                                        "label": {
                                            "formatter": "Break-even",
                                            "position": "insideEndTop",
                                        },
                                    }
                                ]
                                if name == "Your plan"
                                else []
                            ),
                        },
                    }
                    for name, average in marks.items()
                ],
            },
            height=400,
            key="bells",
            alt=f"Bell curves of yearly profit. Your plan averages {marks['Your plan']:.1f} and "
            f"doing nothing averages {marks['Do nothing']:.1f} million",
        )
        st.caption(
            "Higher means more likely. To the left of break-even is a loss. A wider curve means "
            "less certainty."
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "plan": list(years),
                    "bad": years.quantile(0.05).to_numpy(),
                    "average": years.mean().to_numpy(),
                    "good": years.quantile(0.95).to_numpy(),
                    "chance": 100 * (years > 0).mean().to_numpy(),
                }
            ),
            hide_index=True,
            column_config={
                "plan": "Plan",
                "bad": st.column_config.NumberColumn(
                    "Bad year, 1 in 20 (TT$ m)", format="%.1f"
                ),
                "average": st.column_config.NumberColumn(
                    "Average (TT$ m)", format="%.1f"
                ),
                "good": st.column_config.NumberColumn(
                    "Good year, 1 in 20 (TT$ m)", format="%.1f"
                ),
                "chance": st.column_config.NumberColumn(
                    "Chance of a profit (%)", format="%.0f"
                ),
            },
            alt="Bad, average and good year profit for your plan and for doing nothing",
        )
        doubt = Doubt()
        with st.expander("How wrong could our estimates be?"):
            st.markdown(
                f"""Each imagined year has random accidents and customer decisions, and our own
estimates are also wrong by a random amount. These sizes are assumptions, not facts from the data.

- **Customers who accept a 10% increase:** up to {100 * doubt.accept:.0f} points more or fewer than your setting.
- **Claims cost of all cars:** usually within {100 * doubt.claims:.0f}% of the estimate, sometimes further.
- **Claims cost of the risk group:** a further error of about the same size.
- **Customers who accept an increase:** up to {100 * doubt.adverse:.0f}% more costly than your setting.

Your expense and target profit settings stay fixed."""
            )

        steps = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
        curve = pd.DataFrame(
            {
                "accept": [str(s) for s in steps],
                "Your plan": [
                    outcome(cars, plan, replace(market, accept_10=s / 100), assume)[
                        "profit"
                    ]
                    / MILLION
                    for s in steps
                ],
                "Do nothing": today["profit"] / MILLION,
            }
        ).round(1)
        table = compare(cars, plans | {"Your plan": plan}, market, assume)
        bars = table[["plan"]].assign(profit=(table["profit"] / MILLION).round(1))
        left, right = st.columns(2)
        with left:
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
                            "name": name,
                            "encode": {"x": "accept", "y": name},
                            "lineStyle": {"type": style},
                        }
                        for name, style in (
                            ("Your plan", "solid"),
                            ("Do nothing", "dashed"),
                        )
                    ],
                },
                height=360,
                key="curve",
                alt=f"Your plan makes TT${curve['Your plan'].iloc[0]} million if nobody accepts "
                f"and TT${curve['Your plan'].iloc[-1]} million if everyone does; doing nothing "
                f"makes TT${curve['Do nothing'].iloc[0]} million",
            )
        with right:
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
                alt="Expected profit by plan. The highest is "
                f"{bars.loc[bars['profit'].idxmax(), 'plan']}",
            )

# --- Action list ---
if action.open:
    with action:
        st.caption(
            "Cars on active policies that your plan would change, priced for their next full "
            "year. Drivers are a year older by then, so some leave the risk group."
        )
        actions = add_other_policies(renewal_list(vehicles, models, assume, planner))
        has_other = actions["other_policies"] != "none"
        st.markdown(
            f"**{len(actions):,} cars** on {actions['policy_id'].nunique():,} policies would "
            f"change. For **{has_other.sum():,}** of them, the customer also has an active home "
            "or commercial policy: call these customers first."
        )
        if len(actions):
            only_other = st.toggle(
                "Show only customers with other policies", key="only_other"
            )
            shown = actions[has_other] if only_other else actions
            whole = st.column_config.NumberColumn
            st.dataframe(
                shown.head(100),
                hide_index=True,
                column_config={
                    "action": "Action",
                    "policy_id": "Policy",
                    "vehicle_id": "Vehicle",
                    "region": "Region",
                    "age_at_renewal": "Age at renewal",
                    "car_value": whole("Car value", format="%,.0f"),
                    "risk_group": "Risk group",
                    "price_now": whole("Price now", format="%,.0f"),
                    "expected_claims_cost": whole("Expected claims", format="%,.0f"),
                    "new_price": whole("New price", format="%,.0f"),
                    "change_percent": whole("Change", format="%+.1f%%"),
                    "other_policies": "Other policies",
                },
                alt="The cars with the largest changes, and what else each customer holds",
            )
            st.caption(
                f"Showing {min(len(shown), 100):,} of {len(actions):,} cars, largest changes "
                "first. The download has all of them."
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
            "region. A customer who leaves may take their other policies too, and the profit "
            "figures on this page do not count that."
        )
