"""Portfolio optimiser: say what you want, and the computer finds the best prices.

You can also set prices yourself, cluster by cluster, and see the effect on profit.
"""

import time
from dataclasses import astuple, replace
from functools import partial

import numpy as np
import pandas as pd
import streamlit as st

from coral_bay.app import queries
from coral_bay.app.optimiser_charts import (
    frontier_curve,
    increase_bars,
    method_bars,
    money_flow,
    price_bars,
    question_tree,
    region_map,
    region_results,
    tail_bars,
    trade_off_curve,
    year_bars,
)
from coral_bay.risk import statement
from coral_bay.risk.customers import (
    Settings,
    load_holdings,
    load_lines,
    load_owners,
    other_value,
    remove_lowest_scores,
)
from coral_bay.risk.frequency import RISK_AGE, RISK_REGIONS, RISK_VALUE, TEST_YEAR
from coral_bay.risk.optimise import (
    Goal,
    bad_year_average,
    balanced_mix,
    best_prices,
    chance_mix,
    list_choices,
    mix_to_plan,
    robust_mix,
    trade_off,
    who_pays_more,
)
from coral_bay.risk.portfolio import (
    DETAILS,
    RISK_CLUSTER,
    Assumptions,
    add_prices,
    cluster_names,
    cluster_table,
    fair_prices,
    fit_groups,
    group_table,
    real_or_luck,
    set_prices,
    tree_questions,
    which_details_matter,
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
TABS = [
    "1. The plan",
    "2. Why these customers",
    "3. See the impact",
    "4. Test the risk",
    "5. Take action",
    "6. Tail risk",
]
REACTIONS = {"5 in 100": 0.95, "10 in 100": 0.90, "20 in 100": 0.80, "30 in 100": 0.70}
LARGEST = {"10%": 0.10, "25%": 0.25, "50%": 0.50, "100%": 1.00, "Fair price": np.inf}
PROFIT = "Most profit (non-linear programming)"
SAFEST = "Safest in bad years (tail risk management, CVaR)"
BALANCE = "Balance profit and safety (efficient frontier)"
CHANCE = "A good chance of a profit (chance limit)"
ROBUST = "Ready for wrong guesses (robust optimisation)"
LIFETIME = "Most lifetime value (several years, all policies)"
SCORE = "Client score (remove the lowest scores)"
METHODS = {
    PROFIT: "Finds the price for each car that earns the most next year.",
    SAFEST: "Makes the average of the worst 1 in 20 years as good as possible.",
    BALANCE: "You choose how much safety matters. 0 looks only at the average year, and 100 "
    "only at the worst years.",
    CHANCE: "Finds the best average among plans that are likely enough to make a profit.",
    ROBUST: "Tries 24 ways our guesses could be wrong, and makes the worst one as good as "
    "possible.",
    LIFETIME: "Counts the profit on a client's other policies, and what we may still sell "
    "them. All of it is lost if they leave.",
    SCORE: "Does not renew the clients with the lowest scores. It ignores the two price "
    "limits. See the Client scores page.",
}
ONE, ALL = "One method in detail", "All methods side by side"
MAY_LET_GO = (SAFEST, BALANCE, CHANCE, ROBUST)
BIG_GAP = 0.2  # warn if this much of the expected gain is gone in the 1,000 years
GOOD = {"No": 0.0, "Up to 5%": 0.05, "Up to 10%": 0.10}

st.set_page_config(page_title="Portfolio optimiser", layout="wide")
st.title("Portfolio optimiser: motor")
st.caption(
    "Say what you want, and the computer finds the most profitable prices. All data is "
    "synthetic."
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

mode = st.segmented_control(
    "Who sets the prices?",
    ["The computer", "I do"],
    default="The computer",
    required=True,
    key="mode",
)
manual = mode == "I do"


@st.cache_data(ttl=3600, max_entries=30, show_spinner="Imagining 1,000 years...")
def imagined_years(
    change: np.ndarray,
    removed: np.ndarray,
    growth: np.ndarray,
    market: tuple,
    assume: tuple,
) -> pd.DataFrame:
    """Profit in TT$ m in 1,000 imagined years, for the plan and for doing nothing."""
    nothing = Plan(np.zeros(len(change)), np.zeros(len(change), bool))
    pair = {"Your plan": Plan(change, removed, growth), "Do nothing": nothing}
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


@st.cache_data(ttl=3600)
def details_that_matter() -> pd.DataFrame:
    return which_details_matter(vehicles)


@st.cache_resource(ttl=3600)
def found_groups():
    """What the computer finds by itself, learning from the years before the test year."""
    tree = fit_groups(vehicles[vehicles["year"] < TEST_YEAR])
    return tree_questions(tree), group_table(vehicles, tree, models, Assumptions())


@st.cache_data(ttl=3600, max_entries=50)
def possible_plans(goal: tuple, market: tuple, worse: tuple, assume: tuple):
    """The best plan for every share of customers from 80% to 100%."""
    assume = Assumptions(*assume)
    return trade_off(
        set_prices(priced, assume),
        Goal(*goal),
        Market(*market),
        Market(*worse),
        assume,
        [share / 100 for share in range(80, 101)],
    )


@st.cache_data(ttl=3600)
def client_tables():
    return load_owners(), load_holdings(), load_lines()


@st.cache_data(ttl=3600, max_entries=8, show_spinner="Imagining 600 years...")
def imagined_choices(rows: pd.DataFrame, goal: tuple, market: tuple, assume: tuple):
    """What each choice for each group would earn. Slow, so four methods share it."""
    return list_choices(
        rows, Goal(*goal), models, Market(*market), Assumptions(*assume)
    )


def make_best_plan(
    rows: pd.DataFrame,
    method: str,
    goal: Goal,
    market: Market,
    assume: Assumptions,
    safety: int,
    chance: int,
) -> Plan:
    if method == PROFIT:
        return best_prices(rows, goal, market, assume)
    if method == LIFETIME:
        other = other_value(rows, *client_tables(), assume)
        return best_prices(rows, goal, market, assume, other)
    if method == SCORE:
        return remove_lowest_scores(rows, *client_tables(), goal.keep, assume)
    # The limit on customers does not change what a choice earns, so leave it out
    choices = imagined_choices(
        rows, astuple(replace(goal, keep=0.0)), astuple(market), astuple(assume)
    )
    if method == ROBUST:
        mix = robust_mix(choices, goal.keep)
    elif method == CHANCE:
        mix, _ = chance_mix(choices, goal.keep, chance / 100)
    else:
        mix = balanced_mix(
            choices, goal.keep, 1.0 if method == SAFEST else safety / 100
        )
    return mix_to_plan(rows, choices, mix, goal, market)


@st.cache_data(ttl=3600, max_entries=60, show_spinner="Finding the best plan...")
def best_plan_for(
    method: str, goal: tuple, market: tuple, assume: tuple, safety: int, chance: int
):
    plan = make_best_plan(
        set_prices(priced, Assumptions(*assume)),
        method,
        Goal(*goal),
        Market(*market),
        Assumptions(*assume),
        safety,
        chance,
    )
    return plan.change, plan.removed


@st.cache_data(ttl=3600, max_entries=30, show_spinner="Comparing the methods...")
def compare_methods(
    goal: tuple, market: tuple, assume: tuple, safety: int, chance: int
) -> pd.DataFrame:
    """Every method with the same goal, judged on the same 1,000 imagined years."""
    truth, costs = Market(*market), Assumptions(*assume)
    rows = set_prices(priced, costs)
    found = {
        "No change": Plan(np.zeros(len(rows)), np.zeros(len(rows), bool)),
        **{
            m: Plan(*best_plan_for(m, goal, market, assume, safety, chance))
            for m in METHODS
        },
    }
    luck = simulate(rows, found, models, truth, costs, years=1000, doubt=Doubt())
    other = other_value(rows, *client_tables(), costs) * rows["exposure"].to_numpy()
    weights = rows["exposure"].to_numpy()
    table = []
    for name, each in found.items():
        expected = outcome(rows, each, truth, costs)
        stay = np.where(each.removed, 0.0, truth.accepted(each.change))
        table.append(
            {
                "method": name,
                "expected": expected["profit"] / MILLION,
                "average": luck[name].mean() / MILLION,
                "bad": bad_year_average(luck[name].to_numpy()) / MILLION,
                "chance": 100 * (luck[name] > 0).mean(),
                "kept": 100 * expected["customers_kept"],
                "raised": 100 * weights[each.change > 0].sum() / weights.sum(),
                "stopped": 100 * weights[each.removed].sum() / weights.sum(),
                "lifetime": Settings().years
                * (expected["profit"] + (stay * other).sum())
                / MILLION,
            }
        )
    return pd.DataFrame(table)


@st.cache_data(ttl=3600, max_entries=30)
def frontier(goal: tuple, market: tuple, assume: tuple) -> pd.DataFrame:
    """The best average year for each level of safety, in the years used to plan."""
    wanted = Goal(*goal)
    choices = imagined_choices(
        set_prices(priced, Assumptions(*assume)),
        astuple(replace(wanted, keep=0.0)),
        market,
        assume,
    )
    points = []
    for safety in range(0, 101, 10):
        years = choices.profit @ balanced_mix(choices, wanted.keep, safety / 100)
        points.append(
            {
                "safety": safety,
                "bad": bad_year_average(years) / MILLION,
                "average": years.mean() / MILLION,
            }
        )
    return pd.DataFrame(points)


def million(x: float) -> str:
    """TT$20.3 million, ready for markdown."""
    return f"TT\\${abs(x) / MILLION:,.1f} million"


def profit_or_loss(x: float) -> str:
    return f"a {'profit' if x >= 0 else 'loss'} of {million(x)}"


# --- Assumptions ---
with st.sidebar:
    st.header("Your assumptions")
    st.caption("None of these are in the data. Replace them with your own figures.")
    expenses = st.slider(
        "Expenses (% of premium)", 5, 45, 25, key="expenses", persist_state="page"
    )
    target = st.slider(
        "Target profit (% of premium)", 0, 20, 5, key="target", persist_state="page"
    )
    win_cost, new_claims = 15, 10  # only used when a cluster grows
    if manual:
        st.subheader("If you grow a cluster")
        win_cost = st.slider(
            "Cost of winning a customer (% of their price)",
            0,
            60,
            15,
            key="win_cost",
            persist_state="page",
            help="Paid once, on top of normal expenses: advertising, discounts, agents.",
        )
        new_claims = st.slider(
            "Extra claims cost of new customers (%)",
            0,
            50,
            10,
            key="new_claims",
            persist_state="page",
            help="In this data, new customers cost about the same as others over all three "
            "years, but clearly more in 2026. 10% is a cautious middle.",
        )
    st.subheader("If things go wrong")
    adverse = st.slider(
        "Extra claims cost of those who accept (%)",
        0,
        50,
        0,
        key="adverse",
        persist_state="page",
    )
    shock = st.slider(
        "All claims cost more (%)", 0, 30, 0, key="shock", persist_state="page"
    )
    fixed = st.slider(
        "Expenses that stay when customers leave (%)",
        0,
        100,
        0,
        key="fixed",
        persist_state="page",
    )

# --- How should the computer choose? ---
method, safety, chance = PROFIT, 50, 90
side_by_side = False
if not manual:
    side_by_side = (
        st.segmented_control(
            "What do you want to see?",
            [ONE, ALL],
            default=ONE,
            required=True,
            key="show",
            persist_state="page",
        )
        == ALL
    )
if not manual and not side_by_side:
    method = st.selectbox(
        "Which optimisation method?",
        list(METHODS),
        key="method",
        persist_state="page",
    )
    st.caption(
        METHODS[method]
        + (" It may stop insuring some clients." if method in MAY_LET_GO else "")
    )
    if method == BALANCE:
        safety = st.slider(
            "How much should safety matter?",
            0,
            100,
            50,
            step=10,
            key="safety",
            persist_state="page",
        )
    if method == CHANCE:
        chance = st.slider(
            "Smallest chance of a profit (%)",
            50,
            99,
            90,
            key="chance",
            persist_state="page",
        )

# --- What do you want? ---
with st.form("goal") if not manual else st.container(border=True):
    if not manual:
        st.subheader("What do you want?")
        left, right = st.columns(2, gap="large")
        with left:
            keep = st.slider(
                "Keep at least this many customers in every 100",
                80,
                100,
                97,
                key="keep",
                persist_state="page",
            )
            good = st.segmented_control(
                "May good customers pay more?",
                list(GOOD),
                default="No",
                required=True,
                key="good",
                persist_state="page",
                help="Good customers are those we expect to make a profit on.",
            )
        with right:
            largest = st.select_slider(
                "Biggest increase for anyone",
                list(LARGEST),
                value="Fair price",
                key="largest",
                persist_state="page",
                help="A fair price covers a customer's own claims, our expenses and your "
                "target profit.",
            )
    with st.container() if manual else right:
        reaction = st.segmented_control(
            "If a price goes up by 10%, how many customers leave?",
            list(REACTIONS),
            default="10 in 100",
            required=True,
            key="reaction",
            persist_state="page",
            help="Nobody knows the true answer, so try them all. Bigger increases lose more.",
        )
    if not manual:
        st.form_submit_button(
            "Compare the methods" if side_by_side else "Find the best plan",
            type="primary",
            icon=":material/search:",
        )

accept = REACTIONS[reaction]
assume = Assumptions(expenses / 100, target / 100)
market = Market(
    accept,
    adverse / 100,
    shock / 100,
    fixed / 100,
    win_cost / 100,
    new_claims / 100,
)
cars = set_prices(priced, assume)

# --- All methods side by side ---
if side_by_side:
    goal = Goal(keep / 100, LARGEST[largest], GOOD[good])
    st.subheader("All methods, same goal")
    methods = compare_methods(
        astuple(goal), astuple(market), astuple(assume), safety, chance
    )
    st.markdown("**Yearly profit (TT\\$ million)**")
    st.echarts_chart(
        method_bars(methods),
        height=70 + 52 * len(methods),
        key="side_by_side",
        alt="Average year and average of the worst 50 years: "
        + "; ".join(
            f"{r.method} {r.average:.1f} and {r.bad:.1f}" for r in methods.itertuples()
        ),
    )
    st.markdown("**What does each method do, and what do we get?**")
    number = st.column_config.NumberColumn
    st.dataframe(
        methods[
            [
                "method",
                "raised",
                "stopped",
                "kept",
                "average",
                "bad",
                "chance",
                "lifetime",
            ]
        ].assign(method=methods["method"].str.split(" \\(").str[0]),
        hide_index=True,
        column_config={
            "method": "Method",
            "raised": number("Price raised (%)", format="%.0f"),
            "stopped": number("Not renewed (%)", format="%.0f"),
            "kept": number("Customers kept (%)", format="%.0f"),
            "average": number("Average year", format="%.1f"),
            "bad": number("Worst 50 years", format="%.1f"),
            "chance": number("Chance of profit (%)", format="%.0f"),
            "lifetime": number("Lifetime value", format="%.0f"),
        },
        alt="For each method: cars with a higher price, cars not renewed, customers kept, "
        "and profit in average and bad years",
    )
    st.caption(
        "Profit and lifetime value are in TT\\$ million. Every method is judged on the same 1,000 "
        "imagined years, which allow for our guesses being wrong. Worst 50 years: their average "
        "(CVaR). Balance gives safety a weight of 50 in 100, and the chance limit is 90%. Lifetime "
        f"value counts all policies for {Settings().years:.1f} years, and assumes a client who "
        "leaves takes every policy with them."
    )
    with st.expander("What is each method?", icon=":material/info:"):
        st.markdown(
            "\n".join(f"- **{name}:** {text}" for name, text in METHODS.items())
        )
    st.stop()

headline = st.container()  # filled in below, once the plan is known
plan_tab, why, money, risk, action, tail = st.tabs(TABS, key="view", on_change="rerun")

# --- Why these customers ---
if why.open:
    with why:
        st.subheader("How does the computer find loss-making customers?")
        st.markdown(
            "A cluster is a group of customers who are alike. To find clusters that lose money, "
            "the computer tries hundreds of yes-or-no questions, such as *is the driver 22 or "
            "under?* It keeps the question that best separates expensive customers from cheap "
            "ones, then asks again inside each half."
        )
        questions, groups = found_groups()
        st.echarts_chart(
            question_tree(questions, assume.break_even),
            height=380,
            key="questions",
            alt="The questions the computer asked, and the claims cost of each group. The "
            f"dearest group: {groups['who'].iloc[0]}",
        )
        worst = groups.iloc[0]
        st.markdown(
            f"**Did it hold up?** It learned only from the years before {TEST_YEAR}. The dearest "
            f"group cost TT\\${100 * worst['loss_ratio_before']:.0f} in claims for every "
            f"TT\\$100 of price then, and TT\\${100 * worst['loss_ratio_now']:.0f} in "
            f"{TEST_YEAR}, a year it had never seen."
        )
        st.caption(
            "This picture shows the pattern in past claims. The prices come from more detailed "
            "models, which estimate the claims of each car from its age, value, region and use."
        )

        st.subheader("Where are the losses?")
        all_years = [str(y) for y in sorted(vehicles["year"].unique())]

        @st.fragment
        def map_of_losses() -> None:
            with st.container(horizontal=True, vertical_alignment="bottom"):
                shown_year = st.segmented_control(
                    "Year",
                    all_years,
                    default=all_years[-1],
                    required=True,
                    key="map_year",
                    persist_state="page",
                )
                play = st.button("Play the years", icon=":material/play_arrow:")
            without = st.toggle(
                "Take out the risk group", key="map_without", persist_state="page"
            )
            title, picture = st.empty(), st.empty()

            def draw(year: str) -> None:
                results = region_results(vehicles, int(year), assume, not without)
                losing = results.index[results["profit"] < 0].tolist()
                title.markdown(
                    f"**{year}: {len(losing)} of {len(results)} regions lost money**"
                    + (f" ({', '.join(losing)})" if losing else "")
                )
                picture.pydeck_chart(
                    region_map(results),
                    height=460,
                    alt=f"Map of profit by region in {year}. Regions that lost money: "
                    + (", ".join(losing) or "none"),
                )

            if play:
                for year in all_years:
                    draw(year)
                    time.sleep(1.5)
            draw(shown_year)
            st.caption(
                "The number is the profit or loss for every TT\\$100 of price: blue is a "
                "profit, red is a loss, and stronger colours are bigger. Point at a region for "
                "details. Arima is a circle because the map file does not have its border. Map: "
                "© OpenStreetMap contributors, through geoBoundaries."
            )

        map_of_losses()

# --- Set the prices yourself, cluster by cluster ---
if manual:
    with plan_tab:
        matters = details_that_matter()
        st.subheader("Build your own clusters")
        picked = st.pills(
            "Describe customers by (choose one, two or three)",
            list(DETAILS),
            selection_mode="multi",
            default=["Region"],
            key="by",
            persist_state="page",
            help="Choose Region and Age, for example, to see every mix of the two.",
        )
        by = [d for d in DETAILS if d in picked][:3] or ["Region"]
        if len(picked) > 3:
            st.warning(f"Three is the most. Showing {', '.join(by)}.")
        mix = "_".join(by)
        names = cluster_names(vehicles, by)
        clusters = cluster_table(vehicles, names, assume)
        proof = real_or_luck(vehicles, names)
        clusters = clusters.merge(proof, on="cluster")
        costs_more, costs_less = (
            clusters.loc[clusters["verdict"] == v, "cluster"].tolist()
            for v in ("Costs more", "Costs less")
        )
        st.markdown(
            f"This makes **{len(clusters)} clusters**. Compared with their price, "
            f"**{len(costs_more)}** really seem to cost more than average and "
            f"**{len(costs_less)}** less. For the others, the difference could be luck, or there "
            "are too few claims to tell."
        )
        st.caption(
            f"Risk group: under {RISK_AGE}, car worth TT\\${RISK_VALUE:,} or more, in three "
            "regions. It is always shown on its own."
            + (
                " Car values: low is under TT\\$150,000, mid is up to TT\\$250,000, and high is "
                "TT\\$250,000 or more."
                if "Car value" in by
                else ""
            )
            + (
                " Net worth is not in the data. Likely wealthy means the top income band and a "
                "car worth TT\\$250,000 or more."
                if "Likely wealthy" in by
                else ""
            )
        )
        real = matters.loc[matters["real"], "detail"].tolist() if len(matters) else []
        st.markdown(
            "**Details that really seem to matter:** "
            + (", ".join(real) or "none on their own")
            + "."
        )
        with st.expander("Which details matter most?", icon=":material/lightbulb:"):
            if len(matters):
                st.markdown(
                    "Each detail on its own, without the risk group. The cost is what we paid in "
                    "claims for every TT\\$100 of premium, over all years."
                )
                st.dataframe(
                    matters.assign(
                        real=np.where(matters["real"], "Looks real", "Could be luck")
                    ).drop(columns="chance"),
                    hide_index=True,
                    column_config={
                        "detail": "Detail",
                        "cheapest": "Lowest cost group",
                        "cheapest_cost": st.column_config.NumberColumn(
                            "Its cost (TT$)", format="%.0f"
                        ),
                        "dearest": "Highest cost group",
                        "dearest_cost": st.column_config.NumberColumn(
                            "Its cost (TT$) ", format="%.0f"
                        ),
                        "real": "Is the gap real?",
                    },
                    alt="For each customer detail, the lowest and highest cost groups, and "
                    "whether the gap looks real",
                )
            st.caption(
                "A mix can look special because of just one of its details. If a region costs "
                "more, women and men in that region will too."
            )
        ends = clusters
        if len(clusters) > 16:
            others = clusters[clusters["cluster"] != RISK_CLUSTER]
            ends = pd.concat([others.head(8), others.tail(8)])
            st.caption(
                "The charts show the 8 most and the 8 least profitable clusters. The risk group is "
                "left out here, because its loss would hide the others."
            )
        chart = pd.DataFrame(
            {
                "cluster": ends["cluster"] + " (" + ends["status"].str.lower() + ")",
                "profit": (ends["profit"] / MILLION).round(1),
                "before": (100 * ends["margin_before"]).round(0),
                "now": (100 * ends["margin"]).round(0),
            }
        )
        chart["gain"] = chart["profit"].where(chart["profit"] >= 0)
        chart["loss"] = chart["profit"].where(chart["profit"] < 0)
        tall = 90 + 30 * len(chart)
        # Mixes have long names, so their charts need the full width
        left, right = (
            st.columns(2) if len(by) == 1 else (st.container(), st.container())
        )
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
                key=f"profit_{mix}",
                alt=f"Actual profit by cluster. The best is {ends['cluster'].iloc[0]} and "
                f"the worst is {ends['cluster'].iloc[-1]}",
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
                key=f"margin_{mix}",
                alt=f"Profit margin by cluster, {TEST_YEAR} against earlier years",
            )

        st.subheader("Understand one cluster")
        one = st.selectbox(
            "Cluster",
            clusters["cluster"].sort_values(key=lambda c: c != RISK_CLUSTER),
            key=f"one_{mix}",
            persist_state="page",
        )
        facts = clusters.set_index("cluster").loc[one]
        price = fair_prices(cars, cluster_names(cars, by)).loc[one]
        rest = vehicles[vehicles["risk_group"] == 0]
        usual = 100 * rest["incurred"].sum() / rest["premium"].sum()
        with st.container(horizontal=True):
            for label, value in (
                (f"Cars insured in {TEST_YEAR}", f"{facts['exposure']:,.0f}"),
                (
                    "Claims for each TT\\$100 of price",
                    f"TT${facts['cost_per_100']:,.0f}",
                ),
                ("Average price now", f"TT${price['price_now']:,.0f}"),
                ("Average fair price", f"TT${price['fair_price']:,.0f}"),
            ):
                st.metric(label, value, border=True)
        usual_text = f"The average outside the risk group is TT\\${usual:.0f}."
        if facts["verdict"] == "Costs more":
            st.warning(
                f"They cost more than their price suggests. {usual_text} The gap is too big to be "
                "explained easily by luck, so their price is worth reviewing.",
                title="Looks like a real difference",
                icon=":material/trending_up:",
            )
        elif facts["verdict"] == "Costs less":
            st.success(
                f"They cost less than their price suggests. {usual_text} The gap is too big to be "
                "explained easily by luck. These are customers to keep, and to find more of.",
                title="Looks like a real difference",
                icon=":material/trending_down:",
            )
        elif facts["verdict"] == "Too few claims":
            st.info(
                f"They had only {facts['claims']:,.0f} claims in all years. Do not set a "
                "price from so few. Choose fewer details to get bigger clusters.",
                title="Too few claims to tell",
                icon=":material/help:",
            )
        else:
            st.info(
                f"{usual_text} The gap is small enough to be good or bad luck, so do not change "
                "their price because of this cluster alone.",
                title="Could be luck",
                icon=":material/casino:",
            )
        st.caption(
            "Claims are actual, over all years. The fair price is what the models expect for each "
            "car's age, value, region and use, plus expenses and your target profit. The models do "
            "not use gender, marital status, income or occupation."
        )
        with st.expander(f"See all {len(clusters)} clusters", icon=":material/table:"):
            number = st.column_config.NumberColumn
            st.dataframe(
                clusters.assign(
                    profit=clusters["profit"] / MILLION, margin=100 * clusters["margin"]
                )[
                    [
                        "cluster",
                        "exposure",
                        "claims",
                        "cost_per_100",
                        "profit",
                        "margin",
                        "verdict",
                    ]
                ],
                hide_index=True,
                column_config={
                    "cluster": "Cluster",
                    "exposure": number(f"Cars in {TEST_YEAR}", format="%,.0f"),
                    "claims": number("Claims, all years", format="%,d"),
                    "cost_per_100": number(
                        "Claims per TT$100 of price, all years", format="%.0f"
                    ),
                    "profit": number(f"Profit in {TEST_YEAR} (TT$ m)", format="%.1f"),
                    "margin": number(f"Profit per TT$100, {TEST_YEAR}", format="%.0f"),
                    "verdict": "Real or luck?",
                },
                alt="Every cluster with its size, claims cost, profit and verdict",
            )

        st.subheader("What do you want to do with your clusters?")
        st.caption(
            f"You grouped customers by: {', '.join(by).lower()}. Change this above."
        )
        st.caption("Clusters you do not choose keep their price.")
        if {"Gender", "Marital status"} & set(by):
            st.warning(
                "Use gender and marital status to understand customers, not to set prices, unless "
                "legal agrees. Many countries limit pricing by these details.",
                icon=":material/gavel:",
            )
        options = clusters["cluster"].tolist()
        car_names, views = cluster_names(cars, by), (market, assume)
        a, b, c = st.columns(3)
        with a:
            walk_away = st.multiselect(
                "Move to the walk-away price",
                options,
                default=[RISK_CLUSTER] if RISK_CLUSTER in options else [],
                key=f"walk_{mix}",
                persist_state="page",
                help="The price at which a customer reaches your target profit. Only cars "
                "that are expected to lose money get it.",
            )
            cap = st.select_slider(
                "Largest increase allowed",
                ["10%", "25%", "50%", "100%", "No limit"],
                value="No limit",
                key="cap",
                persist_state="page",
                disabled=not walk_away,
            )
        with b:
            rise = st.multiselect(
                "Raise the price", options, key=f"rise_{mix}", persist_state="page"
            )
            rise_by = st.slider(
                "Raise it by (%)",
                1,
                50,
                5,
                key="rise_by",
                persist_state="page",
                disabled=not rise,
            )
        with c:
            stop = st.multiselect(
                "Stop insuring", options, key=f"stop_{mix}", persist_state="page"
            )
            everyone = st.slider(
                "Increase for everyone (%)",
                0,
                20,
                0,
                key="everyone",
                persist_state="page",
                help="Undoing the 10% cut from 2025 is an increase of about 11%.",
            )

        st.markdown("**Grow the good clusters**")
        can_grow = [o for o in options if o != RISK_CLUSTER]
        each_new = pd.Series(
            {
                c: outcome(
                    cars, cluster_plan(cars, car_names, grow=[c], grow_by=1), *views
                )
                for c in can_grow
            }
            if len(can_grow) <= 60
            else {}
        )
        # Suggest only clusters with enough claims, whose real claims are not worse than usual
        trusted = clusters[clusters["verdict"].isin(["Costs less", "Could be luck"])]
        gains = pd.Series(
            {
                c: (x["new_profit"] + x["win_cost"]) / x["new_cars"]
                for c, x in each_new.items()
                if x["new_cars"]
            },
            dtype=float,
        )
        best = gains[gains.index.isin(trusted["cluster"]) & (gains > 0)].nlargest(3)
        left, right = st.columns([2, 1])
        with left:
            grow = st.multiselect(
                "Grow this cluster",
                can_grow,
                key=f"grow_{mix}",
                persist_state="page",
                help="Win more customers like the ones already in it, at the same price.",
            )
        with right:
            grow_by = st.slider(
                "More customers like them (%)",
                1,
                50,
                10,
                key="grow_by",
                persist_state="page",
                disabled=not grow,
            )
        if len(best):
            st.caption(
                "Most profit from each new customer in a normal year, before the cost of winning them: "
                + ", ".join(f"{c} (TT\\${x:,.0f})" for c, x in best.items())
                + "."
            )
        growing = [c for c in grow if c not in stop]
        if growing:
            extra = outcome(
                cars,
                cluster_plan(cars, car_names, grow=growing, grow_by=grow_by / 100),
                *views,
            )
            first, later = extra["new_profit"], extra["new_profit"] + extra["win_cost"]
            size = extra["new_cars"]
            st.markdown(
                f"**Growing {', '.join(growing)} by {grow_by}%** means about **{size:,.0f} more "
                f"cars**. In the first year each one {'adds' if first >= 0 else 'loses'} about "
                f"TT\\${abs(first) / size:,.0f}, or TT\\${abs(first):,.0f} in total. Winning them "
                f"costs TT\\${extra['win_cost']:,.0f}. If they all stay, each later year "
                f"{'adds' if later >= 0 else 'loses'} about TT\\${abs(later):,.0f}."
            )
            payback = extra["win_cost"] / later if later > 0 else np.inf
            if payback > 3:
                st.warning(
                    "The cost of winning these customers takes more than three years to earn back, "
                    "or is never earned back.",
                    title="This growth may not pay for itself",
                    icon=":material/warning:",
                )
            elif first < 0:
                st.info(
                    f"It loses money in the first year, and earns back the cost of winning them "
                    f"after about {payback:.1f} years. That only works if they stay that long.",
                    title="This growth pays for itself later",
                    icon=":material/schedule:",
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
            grow,
            grow_by / 100,
        )


# --- Or let the computer find the best prices ---
else:
    goal = Goal(keep / 100, LARGEST[largest], GOOD[good])
    car_names = cluster_names(cars, ["Region"])

    def planner(rows: pd.DataFrame) -> Plan:
        return make_best_plan(rows, method, goal, market, assume, safety, chance)


plan = (
    planner(cars)
    if manual
    else Plan(
        *best_plan_for(
            method, astuple(goal), astuple(market), astuple(assume), safety, chance
        )
    )
)
plans = standard_plans(cars)
result_of = partial(outcome, cars, market=market, assume=assume)
today, result = result_of(plans["Do nothing"]), result_of(plan)
all_leave = outcome(
    cars, replace(plan, growth=None), replace(market, accept_10=0.0), assume
)
grows = plan.new_share.any()

# --- Headline ---
raised = plan.change > 0
touched = raised.any() or plan.removed.any() or grows
with headline:
    if not manual:
        size = cars["exposure"].to_numpy()
        steps = [
            f"{words} about **{100 * size[who].sum() / size.sum():.0f} in every 100** cars"
            for words, who in (
                ("raise the price for", raised),
                ("stop insuring", plan.removed),
            )
            if who.any()
        ]
        st.subheader("The best plan for your goal")
        st.markdown(
            f"{' and '.join(steps).capitalize()}, and leave the rest alone."
            if steps
            else "Nothing meets your limits and helps, so all prices stay as they are. Try "
            "keeping fewer customers."
        )
    st.markdown("**Yearly profit (TT\\$ million)**")
    boxes = st.columns(5)
    figures = (
        ("No change", today["profit"] / MILLION, None),
        ("Your plan", result["profit"] / MILLION, "If all our guesses are right."),
        None,  # the 1,000-year average, filled in at the end because it is slow
        (
            "If nobody accepts",
            all_leave["profit"] / MILLION,
            "Everyone who is offered an increase leaves, and no new customers join.",
        ),
        (
            "Customers kept (%)",
            100 * result["customers_kept"],
            "Compared with no change. Some customers leave every year anyway.",
        ),
    )
    for box, figure in zip(boxes, figures, strict=True):
        if figure:
            box.metric(figure[0], f"{figure[1]:,.1f}", border=True, help=figure[2])
    AVERAGE = "1,000-year average"
    average_help = (
        "The average of 1,000 imagined years that allow for our guesses being wrong, "
        "and for those who accept an increase having more claims."
    )
    average_box = boxes[2].empty()
    average_box.metric(AVERAGE, "...", border=True, help=average_help)
    verdict, compared = st.empty(), st.empty()
    protected = is_protected(cars, plan, market, assume)
    if touched and protected:
        verdict.success(
            "Your plan only touches customers who are expected to lose money, so you are "
            "no worse off than today even if they all leave."
            + (" That holds even if no new customers join." if grows else ""),
            title="Protected",
            icon=":material/verified_user:",
        )
    elif touched:
        verdict.warning(
            (
                "Your plan could cost you money, because it touches customers who are "
                "expected to be profitable, leaves fixed expenses uncovered, or wins new "
                "customers who cost more than they pay in the first year."
                if manual
                else "This plan relies on enough customers accepting their increase. Good "
                "customers who leave take their profit with them, and some expenses may "
                "stay."
            ),
            title="Not protected",
            icon=":material/warning:",
        )

# --- The computer's plan: who pays more, and what each limit costs ---
if not manual and plan_tab.open:
    with plan_tab:
        st.subheader("Who pays more, and why?")
        groups = who_pays_more(cars, plan, market, assume)
        up = groups[groups["raised"]]
        why_text = {
            "Risk group": "They cost far more than they pay",
            "Others expected to lose money": "We expect a small loss on them",
            "Good customers": "It earns more than we lose from those who leave",
        }
        if len(up):
            st.echarts_chart(
                price_bars(up),
                height=60 + 72 * len(up),
                key="who",
                alt="Average yearly price now and in the plan, for: "
                + ", ".join(up["who"]),
            )
        number = st.column_config.NumberColumn
        st.dataframe(
            groups.assign(
                change=100 * groups["change"],
                stay=100 * groups["stay"],
                reason=np.select(
                    [groups["removed"], groups["raised"]],
                    ["Not renewed", groups["who"].astype(str).map(why_text)],
                    "Left alone",
                ),
            )[
                [
                    "who",
                    "cars",
                    "change",
                    "stay",
                    "expected_claims",
                    "actual_claims",
                    "reason",
                ]
            ],
            hide_index=True,
            column_config={
                "who": "Customers",
                "cars": number("Cars", format="%,.0f"),
                "change": number("Increase (%)", format="%.0f"),
                "stay": number("Would stay (%)", format="%.0f"),
                "expected_claims": number("Expected claims*", format="%.0f"),
                "actual_claims": number(f"Actual, {TEST_YEAR}*", format="%.0f"),
                "reason": "Why?",
            },
            alt="Each group of customers, its average increase, claims and the reason",
        )
        st.caption(
            f"*Claims for every TT\\$100 of price. Above TT\\${100 * assume.break_even:.0f}, we "
            f"lose money. Risk group: under {RISK_AGE}, car worth TT\\${RISK_VALUE:,} or more, "
            f"in {', '.join(RISK_REGIONS[:-1])} or {RISK_REGIONS[-1]}."
        )
        split = st.segmented_control(
            "See the average increase by",
            ["Region", "Age", "Car value"],
            default="Region",
            required=True,
            key="split",
            persist_state="page",
        )
        prices = cars.assign(rise=cars["premium"] * plan.change)
        prices = prices.groupby(cluster_names(cars, [split]))[["rise", "premium"]].sum()
        increases = (prices["rise"] / prices["premium"]).sort_values(ascending=False)
        st.echarts_chart(
            increase_bars(increases),
            height=40 + 28 * len(increases),
            key="split_chart",
            alt=f"Average increase by {split.lower()}, highest for {increases.index[0]}",
        )

        if method == PROFIT:
            st.subheader("What does keeping more customers cost?")
            worse = replace(market, accept_10=max(accept - Doubt().accept, 0))
            curve = possible_plans(
                astuple(goal), astuple(market), astuple(worse), astuple(assume)
            )
            kept = curve.set_index((100 * curve["keep"]).round().astype(int))
            st.echarts_chart(
                trade_off_curve(curve, keep),
                height=360,
                key="trade_off",
                alt=f"Best expected profit for each share of customers kept. Keeping {keep} in 100 "
                f"makes {kept.loc[keep, 'profit'] / MILLION:.1f} million",
            )
            if keep < 100:
                cost = kept.loc[keep, "profit"] - kept.loc[keep + 1, "profit"]
                st.markdown(
                    f"Keeping {keep + 1} customers in every 100 instead of {keep} would "
                    + (
                        f"cost about **{million(cost)}** of profit a year."
                        if cost >= 0.05 * MILLION
                        else "cost almost nothing."
                    )
                )
            unlucky = kept.loc[keep]
            st.caption(
                "Every point is the best plan for that limit. The dashed line is the same plan if "
                f"{100 * Doubt().accept:.0f} more customers in every 100 leave after a 10% increase. "
                f"Your plan would then keep {100 * unlucky['kept_if_worse']:.0f} in 100 customers and "
                f"make {'a profit' if unlucky['profit_if_worse'] >= 0 else 'a loss'} of "
                f"{million(unlucky['profit_if_worse'])}."
            )

# --- See the impact ---
if money.open:
    with money:
        st.subheader("Who pays for whom?")
        st.markdown(
            "Good clusters make a profit, and it goes into a shared pot. Loss-making clusters "
            "take from the pot. What is left is ours to keep."
        )
        sides = zip(
            st.columns(2),
            (("If nothing changes", plans["Do nothing"]), ("With your plan", plan)),
            strict=True,
        )
        for side, (title, each) in sides:
            profits = statement.by_cluster(cars, each, car_names, market, assume)
            flows = statement.who_pays(profits)
            total = profits.sum()
            with side:
                st.markdown(
                    f"**{title}: {'a profit' if total >= 0 else 'a loss'} of "
                    f"{million(total)}**"
                )
                st.echarts_chart(
                    money_flow(flows),
                    height=380,
                    key=f"flow_{title}",
                    alt=f"{title}: "
                    + ", ".join(
                        f"{r.source} to {r.target} {r.amount / MILLION:.1f} million"
                        for r in flows.itertuples()
                    ),
                )
        st.caption(
            "Expected profit in TT\\$ million. Our own money appears when good clusters cannot "
            "cover the losses."
        )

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

# --- Test the risk ---
if risk.open:
    with risk:
        st.subheader("1,000 imagined years")
        years = imagined_years(
            plan.change, plan.removed, plan.new_share, astuple(market), astuple(assume)
        )
        wins = (years > 0).sum()
        better = (years["Your plan"] > years["Do nothing"]).sum()
        st.markdown(
            f"Out of 1,000 imagined years, **your plan makes a profit in {wins['Your plan']:,}**. "
            f"Doing nothing makes a profit in {wins['Do nothing']:,}. "
            f"Your plan does better than doing nothing in **{better:,}**."
        )

        @st.fragment
        def watch() -> None:
            play = st.button("Play the 1,000 years", icon=":material/play_arrow:")
            score, picture = st.empty(), st.empty()

            def draw(count: int) -> None:
                won = (years[:count] > 0).sum()
                score.markdown(
                    f"**After {count:,} years:** your plan made a profit in "
                    f"{won['Your plan']:,}, doing nothing in {won['Do nothing']:,}."
                )
                picture.echarts_chart(
                    year_bars(years, count),
                    height=360,
                    alt=f"How often each profit came up in {count:,} imagined years. Your plan "
                    f"made a profit in {won['Your plan']:,}",
                )

            if play:  # slowly at first, so each year can be seen, then faster
                for count in (
                    1,
                    2,
                    3,
                    5,
                    8,
                    12,
                    20,
                    30,
                    50,
                    80,
                    120,
                    200,
                    350,
                    550,
                    800,
                ):
                    draw(count)
                    time.sleep(0.35)
            draw(len(years))
            st.caption(
                "Each imagined year has its own accidents, storms and customer decisions. The "
                "bars pile up into the bell shape below. This is called a Monte Carlo simulation."
            )

        watch()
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

- **Claims cost of new customers:** up to {100 * doubt.new_claims:.0f} points more or less than your setting.

Your expense, target profit and cost of winning settings stay fixed. If you grow a cluster, we assume you do win the new customers."""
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

# --- Take action ---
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
                "Show only customers with other policies",
                key="only_other",
                persist_state="page",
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

    # --- Help ---
    with st.expander("What do these words mean?", icon=":material/help:"):
        st.markdown(
            f"""- **Price (or premium):** what a customer pays us for a year of insurance.
- **Claim:** what we pay when a customer has an accident or a theft.
- **Expenses:** what it costs to run the business, such as staff and offices.
- **Profit:** the price, less claims and expenses.
- **Fair price:** claims, plus expenses, plus a profit of {100 * assume.profit:.0f}% of the price.
- **Good customer:** one we expect to make a profit on. Nobody can know for sure.
- **Renewal:** when a policy ends and the customer decides whether to stay another year."""
        )
    with st.expander("What should I be careful about?", icon=":material/info:"):
        st.markdown(
            f"""- **These are estimates, not promises.** They come from past claims, and show a year like {TEST_YEAR} with the same customers.
- **Two numbers are our own guesses:** expenses are {100 * assume.expenses:.0f}% of the price, and how many customers leave. You can change both on this page.
- **Other policies are not counted.** If a customer leaves and takes their home policy too, we lose a little more.
- **The data is made up** for practice. No real customers are shown."""
        )

# --- The slow part of the headline: does the plan hold up if our guesses are wrong? ---
years = imagined_years(
    plan.change, plan.removed, plan.new_share, astuple(market), astuple(assume)
)
average = years.mean()
average_box.metric(
    AVERAGE, f"{average['Your plan']:,.1f}", border=True, help=average_help
)
hoped = (result["profit"] - today["profit"]) / MILLION
likely = average["Your plan"] - average["Do nothing"]
if touched and not protected and hoped > 0 and likely < (1 - BIG_GAP) * hoped:
    verdict.warning(
        f"**This plan looks good only if our guesses are right.** Then it makes "
        f"{million(result['profit'])}. Over 1,000 imagined years that allow for wrong guesses, "
        f"it averages {profit_or_loss(average['Your plan'] * MILLION)}. The usual reason: "
        "the customers who accept an increase may have more claims than those who leave.",
        title="Not protected",
        icon=":material/warning:",
    )
if not manual and method == PROFIT and goal.good and touched:
    safe = best_prices(cars, replace(goal, good=0.0), market, assume)
    safe_years = imagined_years(
        safe.change, safe.removed, safe.new_share, astuple(market), astuple(assume)
    )["Your plan"]
    ahead = (years["Your plan"] > safe_years).sum()
    compared.info(
        f"If good customers' prices stay the same, the best plan averages "
        f"{profit_or_loss(safe_years.mean() * MILLION)}. Your plan averages "
        f"{profit_or_loss(average['Your plan'] * MILLION)}, and does better in **{ahead:,} of "
        "the 1,000 years**.",
        title="Is the extra risk worth it?",
        icon=":material/balance:",
    )
if method == CHANCE and not manual:
    reached = 100 * (years["Your plan"] > 0).mean()
    if reached < chance:
        compared.warning(
            f"You asked for a profit in at least {chance} of every 100 years. The best plan "
            f"we found makes one in **{reached:.1f}**. Try keeping fewer customers.",
            title="No plan is that safe",
            icon=":material/warning:",
        )

# --- Tail risk ---
if tail.open and manual:
    with tail:
        st.info('Choose "The computer" at the top of the page to see the tail risk.')
elif tail.open:
    with tail:
        request = astuple(goal), astuple(market), astuple(assume)
        st.subheader("Tail risk: what do the worst years look like?")
        for side, (title, name) in zip(
            st.columns(2),
            (("If nothing changes", "Do nothing"), ("With your plan", "Your plan")),
            strict=True,
        ):
            bad = bad_year_average(years[name].to_numpy())
            with side:
                st.markdown(
                    f"**{title}: the worst 50 years average "
                    f"{profit_or_loss(bad * MILLION)}**"
                )
                st.echarts_chart(
                    tail_bars(years, name),
                    height=320,
                    key=f"tail_{name}",
                    alt=f"{title}, the worst 50 of 1,000 years average {bad:.1f} million",
                )
        st.caption(
            "Each bar counts years. Red bars are the worst 50 of the 1,000 years: the tail. "
            "Tail risk management tries to move the red bars to the right."
        )

        st.subheader("What does safety cost?")
        line = frontier(*request)
        safest, boldest = line.iloc[-1], line.iloc[0]
        st.echarts_chart(
            frontier_curve(line, safety if method == BALANCE else None),
            height=340,
            key="frontier",
            alt=f"The efficient frontier, from an average year of {boldest['average']:.1f} "
            f"million to a safest plan with an average of {safest['average']:.1f} million",
        )
        cost = boldest["average"] - safest["average"]
        gain = safest["bad"] - boldest["bad"]
        st.markdown(
            f"Going from the boldest plan to the safest costs **{million(cost * MILLION)}** in "
            f"an average year, and makes the worst years **{million(gain * MILLION)}** better."
            + (
                " That is almost no trade-off: with your limits, the safe plan is also a "
                "profitable one."
                if cost < 0.5
                else ""
            )
        )
        st.caption(
            "Measured on the 600 years used to build these plans. The charts above use 1,000 "
            "new years, so their figures differ a little."
        )
