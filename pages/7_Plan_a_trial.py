"""Plan a trial: how many good customers would leave if their price went up?"""

import numpy as np
import pandas as pd
import streamlit as st

from coral_bay.app import queries
from coral_bay.risk.frequency import TEST_YEAR
from coral_bay.risk.portfolio import Assumptions
from coral_bay.risk.severity import fit_models, load_claims, load_vehicles
from coral_bay.risk.trial import (
    CHANCE,
    DROP,
    WAIT,
    assign_groups,
    balance,
    chance_of_noticing,
    chance_of_noticing_claims,
    customers_needed,
    describe,
    eligible,
    extra_claims_allowed,
    load_end_dates,
    load_renewals,
    next_to_renew,
    one_page,
    trial_effect,
)

GAIN, LOSS = "#0068c9", "#d1493f"
MILLION = 1e6

st.set_page_config(page_title="Plan a trial", layout="wide")
st.title("Plan a trial: motor prices")
st.caption(
    "Find out how good customers react to a price increase, before raising everyone's. All "
    "data is synthetic."
)

if not queries.warehouse_path().exists():
    st.error(
        "No warehouse found. Run `uv run python -m coral_bay.warehouse.build` first."
    )
    st.stop()


@st.cache_data(ttl=3600, show_spinner="Finding customers who could join...")
def load():
    vehicles = load_vehicles()
    past = vehicles[vehicles["year"] < TEST_YEAR]
    if past["claims"].sum() < 100 or not (vehicles["year"] == TEST_YEAR).any():
        return None
    customers = eligible(vehicles, fit_models(load_claims(), vehicles), Assumptions())
    return customers.merge(load_end_dates(), on="policy_id"), load_renewals()


found = load()
if found is None or found[0].empty:
    st.warning(
        f"The models need motor claims from before {TEST_YEAR}, and {TEST_YEAR}."
    )
    st.stop()
customers, renewals = found
assume = Assumptions()
book = describe(customers, float(renewals["renewed"].iloc[-1]))
renew = 100 * book.renewal

# --- Why ---
st.header("1. Why do we need a trial?")
st.markdown(
    "The optimiser has to guess how many customers leave when their price goes up. We have "
    "never raised prices, so the data cannot tell us."
)
left, right = st.columns(2, gap="large")
with left:
    st.markdown("**Customers who renewed, in every 100**")
    bars = pd.DataFrame(
        {
            "year": [
                f"{y}\n(price {c:+.0%})" if abs(c) >= 0.005 else f"{y}\n(same price)"
                for y, c in zip(renewals["year"], renewals["price_change"], strict=True)
            ],
            "renewed": (100 * renewals["renewed"]).round(1),
        }
    )
    st.echarts_chart(
        {
            "grid": {"left": 8, "right": 8, "top": 24, "bottom": 8},
            "dataset": {"source": bars},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "max": 100, "axisLabel": {"show": False}},
            "series": [
                {
                    "type": "bar",
                    "name": "Renewed",
                    "barMaxWidth": 72,
                    "itemStyle": {"color": GAIN},
                    "label": {"show": True, "position": "top"},
                }
            ],
        },
        height=240,
        key="renewals",
        alt="Customers who renewed in every 100: "
        + ", ".join(
            f"{y} {100 * r:.0f}"
            for y, r in zip(renewals["year"], renewals["renewed"], strict=True)
        ),
    )
with right:
    st.markdown(
        f"**About {100 - renew:.0f} in 100 customers leave every year**, even when their price "
        "does not change. So a trial must compare groups. Counting who leaves is not enough."
    )
    cut = renewals[renewals["price_change"] < -0.005]
    if len(cut):
        year, change = cut["year"].iloc[0], cut["price_change"].iloc[0]
        st.markdown(
            f"**One clue:** in {year}, prices were cut by {-100 * change:.0f}%. Compare its bar "
            "with the others. If renewals hardly moved, price may not matter much to customers. "
            "But a cut is not the same as an increase, so this is not proof."
        )

# --- How big ---
st.header("2. How big should it be?")
months = sorted(customers["end_date"].dt.to_period("M").unique())
left, right = st.columns(2, gap="large")
with left:
    points = st.slider(
        "Smallest fall in renewals worth noticing (customers in every 100)",
        2,
        10,
        round(100 * DROP),
        key="drop",
        help="A smaller fall is harder to tell from luck, so it needs a bigger trial.",
    )
with right:
    start = st.selectbox(
        "Start with renewals in",
        months,
        index=min(WAIT, len(months) - 1),
        format_func=lambda m: m.strftime("%B %Y"),
        key="start",
        help="Leave time for legal to review the trial first.",
    )
drop = points / 100
each = customers_needed(book.renewal, drop)
chosen = next_to_renew(customers, start, 3 * each)
if len(chosen) < 3 * each:
    st.warning(
        f"The trial needs {3 * each:,} customers, but only {len(chosen):,} good customers renew "
        "from that month on. Choose a bigger fall or an earlier start.",
        title="Not enough customers",
        icon=":material/group_off:",
    )
    st.stop()
groups = assign_groups(chosen)
last = groups["end_date"].max().to_period("M")
a, b, c = st.columns(3)
a.metric("Customers in each group", f"{each:,}", border=True)
b.metric(
    "Customers in the trial",
    f"{3 * each:,}",
    border=True,
    help=f"Out of {book.customers:,} good customers.",
)
c.metric("Months of renewals", f"{(last - start).n + 1}", border=True)
sizes = np.unique(np.linspace(100, max(2 * each, 1000), 40).round(-1))
power = pd.DataFrame(
    {
        "size": sizes,
        "chance": [
            round(100 * chance_of_noticing(n, book.renewal, drop), 1) for n in sizes
        ],
    }
)
st.markdown(
    f"**How often would we notice a fall of {points} in 100? (times in every 100 trials)**"
)
st.echarts_chart(
    {
        "tooltip": {"trigger": "axis", "valueFormatter": "%.0f"},
        "grid": {"left": 8, "right": 24, "top": 24, "bottom": 32},
        "dataset": {"source": power},
        "xAxis": {
            "type": "value",
            "name": "Customers in each group",
            "nameLocation": "middle",
            "nameGap": 28,
            "max": float(sizes[-1]),
        },
        "yAxis": {"type": "value", "max": 100},
        "series": [
            {
                "type": "line",
                "name": "Noticed",
                "showSymbol": False,
                "encode": {"x": "size", "y": "chance"},
                "itemStyle": {"color": GAIN},
                "markPoint": {
                    "symbol": "circle",
                    "symbolSize": 14,
                    "data": [{"coord": [each, 100 * CHANCE]}],
                    "label": {
                        "show": True,
                        "position": "bottom",
                        "formatter": "Your trial",
                    },
                },
            }
        ],
    },
    height=260,
    key="power",
    alt=f"With {each:,} customers in each group, the trial notices the fall "
    f"{100 * CHANCE:.0f} times in 100",
)
st.caption(
    "Too small a trial can miss a real fall. If the price makes no difference at all, about 5 "
    "trials in 100 will still show one by luck. These figures compare the 10% group with the "
    "group whose price stays the same."
)

# --- Who ---
st.header("3. Who gets which price?")
st.markdown(
    "The computer lines up customers by region and price, then puts each three neighbours into "
    "the three groups **at random**. So the groups start out alike, and only the price can "
    "explain a real difference."
)
number = st.column_config.NumberColumn
st.dataframe(
    balance(groups).reset_index(),
    hide_index=True,
    column_config={
        "group": "Group",
        "customers": number("Customers", format="%,d"),
        "price": number("Average price before (TT$)", format="%,.0f"),
        "claims_per_100": number("Expected claims per TT$100 of price", format="%.0f"),
    },
    alt="The three groups have the same size, and similar prices and expected claims",
)
st.caption(
    "Left out: the risk group, and customers we already expect to lose money on."
)
st.download_button(
    "Download the customer list",
    groups[["policy_id", "region", "end_date", "group", "price", "new_price"]]
    .round({"price": 2, "new_price": 2})
    .rename(
        columns={
            "policy_id": "Policy number",
            "region": "Region",
            "end_date": "Renewal date",
            "group": "Group",
            "price": "Price now (TT$)",
            "new_price": "Price at renewal (TT$)",
        }
    )
    .to_csv(index=False),
    "trial_customers.csv",
    "text/csv",
    icon=":material/download:",
    on_click="ignore",
)

# --- Cost ---
st.header("4. What could it cost?")
a, b = st.columns(2)
for box, title, accept, extra, words in (
    (a, "If it goes as we guess", 0.90, 0.0, "10 in 100 leave after a 10% increase."),
    (
        b,
        "If it goes badly",
        0.70,
        0.20,
        "30 in 100 leave, and the rest claim 20% more.",
    ),
):
    effect = trial_effect(each, accept, extra, book, assume) / MILLION
    box.metric(f"{title} (TT$ m a year)", f"{effect:+.1f}", border=True)
    box.caption(words)

# --- Decision ---
st.header("5. What would change our mind?")
falls = np.arange(0, 21)
allowed = pd.DataFrame(
    {
        "renewals": [f"{renew - f:.0f}" for f in falls],
        "extra": [
            round(100 * extra_claims_allowed(0.10, f / 100, book, assume), 1)
            for f in falls
        ],
    }
)
st.markdown("**The most extra claims we can afford after a 10% increase (%)**")
st.echarts_chart(
    {
        "tooltip": {"trigger": "axis", "valueFormatter": "%.0f"},
        "grid": {"left": 8, "right": 24, "top": 24, "bottom": 32},
        "dataset": {"source": allowed},
        "xAxis": {
            "type": "category",
            "name": "Customers who renew, in every 100",
            "nameLocation": "middle",
            "nameGap": 28,
        },
        "yAxis": {"type": "value", "min": 0},
        "series": [
            {
                "type": "line",
                "name": "Extra claims we can afford",
                "showSymbol": False,
                "areaStyle": {"opacity": 0.15},
                "itemStyle": {"color": GAIN},
            }
        ],
    },
    height=280,
    key="decision",
    alt=f"If nobody leaves we can afford {allowed['extra'].iloc[0]:.0f}% more claims. If 20 more "
    f"in 100 leave, {allowed['extra'].iloc[-1]:.0f}%",
)
st.markdown(
    f"Below the line, the increase makes money. Above it, we lose. Even if renewals fall from "
    f"{renew:.0f} to {renew - 16:.0f} in 100, it still pays unless the rest claim more than "
    f"**{allowed['extra'].iloc[16]:.0f}%** extra. So **extra claims matter more than customers "
    "leaving**."
)
cars = book.customers / 3 * book.renewal * book.cars
seen = 100 * chance_of_noticing_claims(cars, book.claim_rate, 0.10)
st.warning(
    "Claims are rare and vary a lot. Even with every good customer in the trial, one year would "
    f"have only about a {seen:.0f}% chance of noticing 10% more claims. For an early clue, check "
    "whether the customers who left had fewer past claims than those who stayed.",
    title="This trial shows who leaves, not whether the rest claim a little more",
    icon=":material/visibility_off:",
)

# --- Next ---
st.header("6. Before you start")
st.markdown(
    """1. **Ask legal** whether similar customers may be charged different prices.
2. **Agree the answer** to a customer who asks why their price went up.
3. **Write down the plan** and do not change it once the trial starts.
4. **Wait until the end to decide.** Stopping as soon as the result looks good lets luck decide."""
)
st.download_button(
    "Download the one-page plan",
    one_page(book, drop, each, groups, assume),
    "trial_plan.md",
    "text/markdown",
    icon=":material/description:",
    type="primary",
    on_click="ignore",
)
st.caption(
    f"Assumes expenses are {100 * assume.expenses:.0f}% of the price, and looks at one year of "
    "profit. A customer who leaves may also take their other policies away."
)
