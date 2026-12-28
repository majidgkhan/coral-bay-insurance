"""Portfolio optimiser: choose what to do with customers, and see the effect on profit.

The Simple view is for anyone. The Detailed view has clusters, a statement and settings.
"""

import time
from dataclasses import astuple, replace
from functools import partial

import numpy as np
import pandas as pd
import streamlit as st

from coral_bay.app import queries
from coral_bay.app.optimiser_charts import (
    money_flow,
    question_tree,
    region_map,
    region_results,
    year_bars,
)
from coral_bay.risk import statement
from coral_bay.risk.frequency import RISK_AGE, RISK_REGIONS, RISK_VALUE, TEST_YEAR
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
    make_plan,
    outcome,
    renewal_list,
    simulate,
    standard_plans,
)
from coral_bay.risk.severity import fit_models, load_claims, load_vehicles

MILLION = 1e6
GAIN, LOSS, TOTAL = "#0068c9", "#d1493f", "#7d8492"
NOTHING = "Do nothing"
TABS = [
    "1. Find clusters",
    "2. Choose a plan",
    "3. See the impact",
    "4. Test the risk",
    "5. Take action",
]

st.set_page_config(page_title="Portfolio optimiser", layout="wide")
st.title("Portfolio optimiser: motor")
st.caption(
    "See which customers lose money, choose what to do, and see the likely effect on "
    "profit. All data is synthetic."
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
    "How much detail do you want?",
    ["Simple", "Detailed"],
    default="Simple",
    required=True,
    key="mode",
)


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


# --- Simple view: the problem, choose a plan, what would happen, what to do next ---
def million(x: float) -> str:
    """TT$20.3 million, ready for markdown."""
    return f"TT\\${abs(x) / MILLION:,.1f} million"


def profit_or_loss(x: float) -> str:
    return "profit" if x >= 0 else "loss"


if mode == "Simple":
    assume = Assumptions()
    cars = set_prices(priced, assume)
    last = vehicles[vehicles["year"] == TEST_YEAR]
    last = last.assign(
        profit=last["premium"] * (1 - assume.expenses) - last["incurred"]
    )
    group = last[last["risk_group"] == 1]
    group_profit = group["profit"].sum()
    rest_profit = last["profit"].sum() - group_profit
    share = 100 * group["exposure"].sum() / last["exposure"].sum()

    st.header("1. The problem")
    if len(group):
        paid_out = 100 * group["incurred"].sum() / group["premium"].sum()
        words, picture = st.columns(2, gap="large")
        with words:
            st.markdown(
                f"In {TEST_YEAR}, one small group of customers "
                f"{'lost' if group_profit < 0 else 'made'} **{million(group_profit)}**. "
                f"Everyone else {'lost' if rest_profit < 0 else 'made'} "
                f"**{million(rest_profit)}**."
            )
            st.markdown(
                f"**Who are they?** About {share:.0f} in every 100 cars. The driver is under "
                f"{RISK_AGE}, the car is worth TT\\${RISK_VALUE:,} or more, and they live in "
                f"{', '.join(RISK_REGIONS[:-1])} or {RISK_REGIONS[-1]}."
            )
            st.markdown(
                f"**Why does it happen?** For every TT\\$100 they paid us, we paid out "
                f"TT\\${paid_out:.0f} in claims. Their price is too low for their risk."
            )
        with picture:
            st.markdown(f"**Profit or loss in {TEST_YEAR} (TT\\$ million)**")
            sides = pd.DataFrame(
                {
                    "who": ["Everyone else", "The risk group"],
                    "profit": [
                        round(x / MILLION, 1) for x in (rest_profit, group_profit)
                    ],
                }
            )
            sides["gain"] = sides["profit"].where(sides["profit"] >= 0)
            sides["loss"] = sides["profit"].where(sides["profit"] < 0)
            st.echarts_chart(
                {
                    "grid": {"left": 8, "right": 48, "top": 8, "bottom": 8},
                    "dataset": {"source": sides[["who", "gain", "loss"]]},
                    "xAxis": {"type": "value", "axisLabel": {"show": False}},
                    "yAxis": {
                        "type": "category",
                        "inverse": True,
                        "axisLine": {"onZero": False},
                    },
                    "series": [
                        {
                            "type": "bar",
                            "name": name,
                            "stack": "profit",
                            "encode": {"x": column, "y": "who"},
                            "itemStyle": {"color": color},
                            "label": {
                                "show": True,
                                "position": "right",
                                "formatter": "%+.1f",
                            },
                        }
                        for name, column, color in (
                            ("Profit", "gain", GAIN),
                            ("Loss", "loss", LOSS),
                        )
                    ],
                },
                height=160,
                key="problem",
                alt=f"Everyone else: {sides['profit'][0]:+.1f} million. "
                f"The risk group: {sides['profit'][1]:+.1f} million",
            )
    else:
        st.markdown(f"No customers were in the risk group in {TEST_YEAR}.")

    st.header("2. Choose a plan")
    choices = {
        "Charge the risk group a fair price": (
            "A price that covers their claims, our expenses and a small profit.",
            partial(make_plan, risk_group_only=True),
        ),
        "Raise the risk group's price by up to 25%": (
            "A gentler step. They may still pay less than they cost.",
            partial(make_plan, risk_group_only=True, cap=0.25),
        ),
        "Stop insuring the risk group": (
            "We do not renew their policies.",
            lambda rows: Plan(
                np.zeros(len(rows)), (rows["risk_group"] == 1).to_numpy()
            ),
        ),
        "Raise everyone's price by 10%": (
            "All customers pay more, including the good ones.",
            partial(make_plan, everyone=0.10, cap=0.0),
        ),
        NOTHING: ("All prices stay as they are.", partial(make_plan, cap=0.0)),
    }
    pick, react = st.columns(2, gap="large")
    with pick:
        choice = st.radio(
            "What should we do?",
            list(choices),
            captions=[caption for caption, _ in choices.values()],
            key="choice",
            persist_state="page",
        )
    with react:
        reactions = {"Few leave": 0.95, "Some leave": 0.90, "Many leave": 0.70}
        reaction = st.segmented_control(
            "How would customers react to a higher price?",
            list(reactions),
            default="Some leave",
            required=True,
            key="reaction",
            persist_state="page",
        )
        st.caption(
            f"{reaction}: if a price goes up by 10%, about "
            f"{100 * (1 - reactions[reaction]):.0f} in 100 customers leave. Bigger increases "
            "lose more. Nobody knows the true answer, so try all three."
        )

    market = Market(accept_10=reactions[reaction])
    plans = {name: make(cars) for name, (_, make) in choices.items()}
    results = {n: outcome(cars, p, market, assume) for n, p in plans.items()}
    plan, result, today = plans[choice], results[choice], results[NOTHING]
    touched = (plan.change > 0) | plan.removed
    if_all_leave = outcome(cars, plan, replace(market, accept_10=0.0), assume)["profit"]

    st.header("3. What would happen")
    a, b, c = st.columns(3)
    for box, label, x in (
        (a, "if nothing changes", today["profit"]),
        (b, "with this plan", result["profit"]),
    ):
        box.metric(
            f"Yearly {profit_or_loss(x)} {label}",
            f"TT${abs(x) / MILLION:,.1f}m",
            border=True,
        )
    c.metric(
        "Customers who stay",
        f"{100 * result['customers_kept']:.0f} in 100",
        border=True,
    )
    if not touched.any():
        st.info(
            f"Nothing changes, so we expect {'a profit' if today['profit'] >= 0 else 'a loss'} "
            f"of {million(today['profit'])}. Choose another plan above to compare.",
            title="This is where we are today",
            icon=":material/info:",
        )
    elif is_protected(cars, plan, market, assume):
        st.success(
            (
                "These customers cost us more than they pay, so we do better without them. "
                if plan.removed.any()
                else "It only changes prices for customers who cost us more than they pay. Even "
                "if every one of them says no and leaves, we still expect a "
                f"{'profit' if if_all_leave >= 0 else 'loss'} of {million(if_all_leave)}. "
            )
            + "Our good customers are not affected.",
            title="We can afford to lose these customers",
            icon=":material/verified_user:",
        )
    else:
        st.warning(
            "It also raises prices for good customers. Each one who leaves takes their "
            "profit with them.",
            title="Be careful with this plan",
            icon=":material/warning:",
        )
    if (plan.change > 0).any():
        size = cars["exposure"].to_numpy()[touched]
        old = cars["premium"].to_numpy()[touched]
        change = plan.change[touched]
        stays = (market.accepted(change) * size).sum() / size.sum()
        st.markdown(
            f"**For the customers whose price goes up:** the average yearly price goes from "
            f"TT\\${round(old.sum() / size.sum(), -2):,.0f} to "
            f"TT\\${round((old * (1 + change)).sum() / size.sum(), -2):,.0f}. "
            f"About {100 * stays:.0f} in 100 of them would stay."
        )

    sure, compared = st.columns(2, gap="large")
    with sure:
        st.markdown("**How sure are we?**")
        years = imagined_years(
            plan.change, plan.removed, plan.new_share, astuple(market), astuple(assume)
        )
        good_years = 100 * (years > 0).mean()
        st.markdown(
            "Some years have more accidents than others. So the computer imagined 1,000 "
            "different years, some lucky and some unlucky. This is a tougher test than the "
            "figures above: it also allows for our estimates being wrong, and for the "
            "customers who accept a higher price having more claims."
        )
        bars = {"Do nothing": "If nothing changes"}
        if touched.any():
            bars = {"Your plan": "With this plan"} | bars
        for column, label in bars.items():
            st.progress(
                float(good_years[column] / 100),
                text=f"{label}: a profit in **{good_years[column]:.0f} of every 100** years",
            )
        shown = "Your plan" if touched.any() else "Do nothing"
        bad_year = MILLION * years[shown].quantile(0.05)
        st.markdown(
            f"In a very bad year, the kind that comes about 1 year in 20, expect a "
            f"{'profit' if bad_year >= 0 else 'loss'} of about {million(bad_year)}"
            f"{' or worse' if bad_year < 0 else ' or less'}."
        )
    with compared:
        st.markdown("**Expected profit for each plan (TT\\$ million)**")
        table = pd.DataFrame(
            {
                "plan": list(results),
                "profit": [round(r["profit"] / MILLION, 1) for r in results.values()],
            }
        )
        table["yours"] = table["profit"].where(table["plan"] == choice)
        table["others"] = table["profit"].where(table["plan"] != choice)
        st.echarts_chart(
            {
                "legend": {"top": 0},
                "grid": {"left": 8, "right": 48, "top": 36, "bottom": 8},
                "dataset": {"source": table[["plan", "yours", "others"]]},
                "xAxis": {"type": "value", "axisLabel": {"show": False}},
                "yAxis": {
                    "type": "category",
                    "inverse": True,
                    "axisLine": {"onZero": False},
                    "axisLabel": {"interval": 0, "width": 170, "overflow": "break"},
                },
                "series": [
                    {
                        "type": "bar",
                        "name": name,
                        "stack": "profit",
                        "encode": {"x": column, "y": "plan"},
                        "itemStyle": {"color": color},
                        "label": {
                            "show": True,
                            "position": "right",
                            "formatter": "%+.1f",
                        },
                    }
                    for name, column, color in (
                        ("Your choice", "yours", GAIN),
                        ("Other plans", "others", TOTAL),
                    )
                ],
            },
            height=300,
            key="compared",
            alt="Expected profit in millions: "
            + ", ".join(f"{p} {x:+.1f}" for p, x in table[["plan", "profit"]].values),
        )

    st.header("4. What to do next")
    if touched.any():
        make = choices[choice][1]
        actions = add_other_policies(renewal_list(vehicles, models, assume, make))
        call_first = (actions["other_policies"] != "none").sum()
        st.markdown(
            f"""This plan changes **{len(actions):,} cars** at their next renewal.

1. **Download the list** below. It opens in Excel.
2. **Ask legal to review it.** Pricing by age or area may have rules.
3. **Call {call_first:,} of them first.** Those customers also have a home or business policy with us, and could take that away too.
4. **{"Tell the customers in good time" if plan.removed.any() else "Send the new prices"}** before each policy is due for renewal."""
        )
        st.download_button(
            "Download the customer list",
            actions.rename(
                columns={
                    "action": "What to do",
                    "policy_id": "Policy number",
                    "vehicle_id": "Vehicle number",
                    "region": "Region",
                    "age_at_renewal": "Driver age at renewal",
                    "car_value": "Car value (TT$)",
                    "risk_group": "In the risk group",
                    "price_now": "Price now (TT$)",
                    "expected_claims_cost": "Expected claims in a year (TT$)",
                    "new_price": "New price (TT$)",
                    "change_percent": "Change (%)",
                    "other_policies": "Other policies with us",
                }
            ).to_csv(index=False),
            "customer_list.csv",
            "text/csv",
            icon=":material/download:",
            type="primary",
            on_click="ignore",
        )
    else:
        st.markdown("Nothing to do: no prices change. Choose a plan in step 2.")

    with st.expander("What do these words mean?", icon=":material/help:"):
        st.markdown(
            f"""- **Price (or premium):** what a customer pays us for a year of insurance.
- **Claim:** what we pay when a customer has an accident or a theft.
- **Expenses:** what it costs to run the business, such as staff and offices.
- **Profit:** the price, less claims and expenses.
- **Fair price:** claims, plus expenses, plus a profit of {100 * assume.profit:.0f}% of the price.
- **Renewal:** when a policy ends and the customer decides whether to stay another year."""
        )
    with st.expander("What should I be careful about?", icon=":material/info:"):
        st.markdown(
            f"""- **These are estimates, not promises.** They come from past claims, and show a year like {TEST_YEAR} with the same customers.
- **Two numbers are our own guesses:** expenses are {100 * assume.expenses:.0f}% of the price, and how many customers leave. You can change both under **Detailed**.
- **Other policies are not counted.** If a customer leaves and takes their home policy too, we lose a little more.
- **The data is made up** for practice. No real customers are shown."""
        )
    st.stop()

# --- Detailed view: assumptions ---
with st.sidebar:
    st.header("Your assumptions")
    st.caption("None of these are in the data. Replace them with your own figures.")
    expenses = st.slider(
        "Expenses (% of premium)", 5, 45, 25, key="expenses", persist_state="page"
    )
    target = st.slider(
        "Target profit (% of premium)", 0, 20, 5, key="target", persist_state="page"
    )
    accept = st.slider(
        "Customers who accept a 10% increase (%)",
        0,
        100,
        90,
        key="accept",
        persist_state="page",
        help="Bigger increases lose more. At 90%, a 20% increase keeps 81%.",
    )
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

assume = Assumptions(expenses / 100, target / 100)
market = Market(
    accept / 100,
    adverse / 100,
    shock / 100,
    fixed / 100,
    win_cost / 100,
    new_claims / 100,
)
cars = set_prices(priced, assume)

headline = st.container()  # filled in below, once the plan is known
find, choose, money, risk, action = st.tabs(TABS, key="view", on_change="rerun")

# --- Find clusters ---
if find.open:
    with find:
        st.subheader("What the computer found by itself")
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
            "The computer was not told about the risk group. The page uses a slightly wider one "
            f"(under {RISK_AGE}), because the claims show that drivers up to that age cost more."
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

# --- Build clusters and choose a plan ---
with find:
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
    left, right = st.columns(2) if len(by) == 1 else (st.container(), st.container())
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
            ("Claims for each TT\\$100 of price", f"TT${facts['cost_per_100']:,.0f}"),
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

with choose:
    st.subheader("What do you want to do with your clusters?")
    st.caption(
        f"You grouped customers by: {', '.join(by).lower()}. Change this in step 1."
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
            c: outcome(cars, cluster_plan(cars, car_names, grow=[c], grow_by=1), *views)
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


plan = planner(cars)
plans = standard_plans(cars)
result_of = partial(outcome, cars, market=market, assume=assume)
today, result = result_of(plans["Do nothing"]), result_of(plan)
all_leave = outcome(
    cars, replace(plan, growth=None), replace(market, accept_10=0.0), assume
)
grows = plan.new_share.any()

# --- Headline ---
with headline:
    figures = (
        ("Profit, no change (TT$ m)", today["profit"] / MILLION, None),
        ("Profit, your plan (TT$ m)", result["profit"] / MILLION, None),
        (
            "If nobody accepts (TT$ m)",
            all_leave["profit"] / MILLION,
            "Everyone who is offered an increase leaves, and no new customers join.",
        ),
        ("Customers kept (%)", 100 * result["customers_kept"], None),
    )
    for box, (label, value, text) in zip(st.columns(4), figures, strict=True):
        box.metric(label, f"{value:,.1f}", border=True, help=text)
    if (plan.change > 0).any() or plan.removed.any() or grows:
        if is_protected(cars, plan, market, assume):
            st.success(
                "Your plan only touches customers who are expected to lose money, so you are "
                "no worse off than today even if they all leave."
                + (" That holds even if no new customers join." if grows else ""),
                title="Protected",
                icon=":material/verified_user:",
            )
        else:
            st.warning(
                "Your plan could cost you money, because it touches customers who are "
                "expected to be profitable, leaves fixed expenses uncovered, or wins new "
                "customers who cost more than they pay in the first year.",
                title="Not protected",
                icon=":material/warning:",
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
