"""Client scores: one row per motor client, with a score and what to do next."""

import pandas as pd
import streamlit as st

from coral_bay.app import queries
from coral_bay.risk.customers import (
    ACTIONS,
    LET_GO,
    Settings,
    best_own_claims,
    choose,
    history,
    load_holdings,
    load_lines,
    load_rows,
    score_clients,
    test_scores,
)
from coral_bay.risk.frequency import TEST_YEAR
from coral_bay.risk.portfolio import Assumptions, which_details_matter
from coral_bay.risk.scenarios import next_year
from coral_bay.risk.severity import fit_models, load_claims, load_vehicles

st.set_page_config(page_title="Client scores", layout="wide")
st.title("Client scores: motor")
st.caption(
    "One row for each client: their past, their predicted next year, what they are worth, "
    "and a score from 0 to 100. All data is synthetic."
)

if not queries.warehouse_path().exists():
    st.error(
        "No warehouse found. Run `uv run python -m coral_bay.warehouse.build` first."
    )
    st.stop()


@st.cache_resource(ttl=3600, show_spinner="Reading every client...")
def load():
    vehicles, assume = load_vehicles(), Assumptions()
    past = vehicles[vehicles["year"] < TEST_YEAR]
    if past["claims"].sum() < 100 or not (vehicles["year"] == TEST_YEAR).any():
        return None
    models = fit_models(load_claims(), vehicles)
    rows = load_rows(models, vehicles, assume)
    return {
        "rows": rows,
        "cars": next_year(rows, models, assume),
        "past": history(rows),
        "holdings": load_holdings(),
        "lines": load_lines(),
        "own": best_own_claims(rows),
        "details": which_details_matter(vehicles[vehicles["year"] < TEST_YEAR]),
    }


found = load()
if found is None or found["cars"].empty:
    st.warning(
        f"The models need motor claims from before {TEST_YEAR}, and {TEST_YEAR}."
    )
    st.stop()
assume = Assumptions()

with st.sidebar:
    st.header("Build the score")
    st.caption("How much should each part count?")
    price = st.slider("Price against predicted claims", 0, 100, 50, key="w_price")
    lifetime = st.slider("Lifetime value", 0, 100, 30, key="w_life")
    cross = st.slider("Cross-sell potential", 0, 100, 20, key="w_cross")
    st.header("Predict next year")
    own = st.slider(
        "How much a client's own past claims count (%)",
        0,
        100,
        round(100 * found["own"]),
        key="own",
        help="It starts at the value that predicted 2025 best from 2024.",
    )
    st.header("Decide")
    cut = st.slider("A low score is below", 0, 100, 30, key="cut")

settings = Settings(own / 100, price, lifetime, cross)
common = (found["holdings"], found["lines"], settings, assume)
clients = score_clients(found["cars"], found["past"], *common)
clients["action"] = choose(clients, cut)

# --- Overview ---
groups = clients.groupby("action").agg(
    clients=("score", "size"),
    score=("score", "mean"),
    predicted=("predicted_lr", "mean"),
    yearly=("yearly_profit", "sum"),
)
groups = groups.reindex([a for a in ACTIONS if a in groups.index]).reset_index()
number = st.column_config.NumberColumn
st.subheader("What the scores suggest")
st.dataframe(
    groups.assign(
        predicted=100 * groups["predicted"],
        yearly=groups["yearly"] / 1e6,
        why=groups["action"].map(ACTIONS),
    ),
    hide_index=True,
    column_config={
        "action": "Suggestion",
        "clients": number("Clients", format="%,d"),
        "score": number("Average score", format="%.0f"),
        "predicted": number("Predicted claims per TT$100", format="%.0f"),
        "yearly": number("Motor profit next year (TT$ m)", format="%.1f"),
        "why": "Why?",
    },
    alt="The number of clients, average score and predicted profit for each suggestion",
)

# --- The table ---
st.subheader("Every client")
years = sorted(c for c in clients if c.startswith("lr_"))
search = st.text_input("Find a client number", key="search", width=300)
show = st.pills(
    "Show only", groups["action"].tolist(), selection_mode="multi", key="show"
)
shown = clients.reset_index().sort_values("score")
if search.strip():
    shown = shown[
        shown["customer_id"].str.contains(search.strip(), case=False, regex=False)
    ]
if show:
    shown = shown[shown["action"].isin(show)]
percent = [*years, "predicted_lr"]
columns = [
    "customer_id",
    "score",
    "action",
    *years,
    "predicted_lr",
    "demographic_points",
    "price_points",
    "lifetime_points",
    "cross_sell_points",
    "lifetime_value",
    "cross_sell",
    "holds",
    "region",
    "age",
    "cars",
    "price",
]
table = shown[columns].assign(**{c: 100 * shown[c] for c in percent})
names = {
    "customer_id": "Client",
    "score": "Score",
    "action": "Suggestion",
    **{c: f"Claims {c[3:]}" for c in years},
    "predicted_lr": "Predicted",
    "demographic_points": "Demographics",
    "price_points": "Price part",
    "lifetime_points": "Lifetime part",
    "cross_sell_points": "Cross-sell part",
    "lifetime_value": "Lifetime value (TT$)",
    "cross_sell": "Cross-sell value (TT$)",
    "holds": "Other policies",
    "region": "Region",
    "age": "Age",
    "cars": "Cars",
    "price": "Yearly price (TT$)",
}
text = ("customer_id", "action", "holds", "region")
st.dataframe(
    table.head(500),
    hide_index=True,
    column_config={
        c: name if c in text else number(name, format="%,.0f")
        for c, name in names.items()
    }
    | {
        "score": st.column_config.ProgressColumn(
            "Score", min_value=0, max_value=100, format="%.0f"
        )
    },
    alt="One row for each client, lowest score first",
)
st.caption(
    f"Showing {min(len(table), 500):,} of {len(table):,} clients, lowest score first. Claims, and the prediction "
    f"for next year, are for every TT\\$100 of price: above {100 * assume.break_even:.0f} loses money. Demographics "
    "are how many dollars better (+) or worse (−) than the average client the models "
    "expect them to be, from their age, region, car and its use."
)
st.download_button(
    "Download the table",
    table.round(1).rename(columns=names).to_csv(index=False),
    "client_scores.csv",
    "text/csv",
    icon=":material/download:",
    on_click="ignore",
)

# --- One client ---
st.subheader("Why did a client get this score?")
if len(shown):
    one = st.selectbox("Client", shown["customer_id"].head(500), key="one")
    c = clients.loc[one]
    past = ", ".join(f"{y[3:]}: {100 * c[y]:.0f}" for y in years if pd.notna(c[y]))
    total = max(price + lifetime + cross, 1)
    parts = [
        ("Price", c["price_points"], price),
        ("Lifetime value", c["lifetime_points"], lifetime),
        ("Cross-sell", c["cross_sell_points"], cross),
    ]
    sums = " + ".join(f"{p:.0f} × {100 * w / total:.0f}%" for _, p, w in parts)
    value = c["lifetime_value"]
    money = f"{'−' if value < 0 else ''}TT\\${abs(value):,.0f}"
    st.markdown(
        f"""**{one}: score {c["score"]:.0f}. {c["action"]}.** {ACTIONS[c["action"]]}.

- **Past claims per TT\\$100:** {past or "none on record"}.
- **Predicted next year:** {100 * c["predicted_lr"]:.0f}. Break-even is {100 * assume.break_even:.0f}.
- **Lifetime value:** {money}, if nothing changes. That is one year's profit, times {settings.years:.1f}.
- **Cross-sell value:** TT\\${c["cross_sell"]:,.0f}. They hold: {c["holds"]}.
- **Score:** {sums} = **{c["score"]:.0f}** (price, lifetime value, cross-sell)."""
    )
    if c["past_claims"] == 0 and c["predicted_lr"] > assume.break_even:
        st.info(
            "Most drivers have no claim in most years, even risky ones. The prediction comes "
            "from what similar drivers with similar cars cost us.",
            title="Why is a client with no claims expected to lose money?",
            icon=":material/help:",
        )
else:
    st.info("No client matches. Clear the search or the filter.")

# --- Proof ---
st.subheader("Does the score really work?")
st.markdown(
    f"We scored clients as if it were the end of {TEST_YEAR - 1}, put them into five equal groups, "
    f"and then looked at what they really cost in {TEST_YEAR}."
)
proof = test_scores(
    found["rows"], settings, found["holdings"], found["lines"], assume
).reset_index(drop=True)
labels = ["Worst fifth", "2", "3", "4", "Best fifth"]
proof.insert(0, "group", [labels[i] for i in range(len(proof))])
st.markdown(f"**Claims for every TT\\$100 of price in {TEST_YEAR}**")
st.echarts_chart(
    {
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "valueFormatter": "%.0f"},
        "grid": {"left": 8, "right": 8, "top": 40, "bottom": 8},
        "dataset": {
            "source": proof[["group", "Overall score", "Past loss ratio only"]].round(0)
        },
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value"},
        "series": [
            {
                "type": "bar",
                "name": name,
                "itemStyle": {"color": colour},
                "label": {"show": True, "position": "top"},
            }
            for name, colour in (
                ("Overall score", "#0068c9"),
                ("Past loss ratio only", "#7d8492"),
            )
        ],
    },
    height=320,
    key="proof",
    alt="Claims by fifth of clients. Overall score: "
    + ", ".join(f"{x:.0f}" for x in proof["Overall score"])
    + ". Past loss ratio only: "
    + ", ".join(f"{x:.0f}" for x in proof["Past loss ratio only"]),
)
st.markdown(
    "**How to read it:** a good score has its tallest bar on the left, then falls to the right. "
    "Past loss ratio alone does not do that here. Most clients have no claims in a year, so one "
    "bad year is mostly bad luck."
)

# --- Demographics ---
with st.expander("How is each demographic group doing?", icon=":material/groups:"):
    details = found["details"]
    if len(details):
        st.dataframe(
            details.assign(
                real=details["real"].map({True: "Looks real", False: "Could be luck"})
            ).drop(columns="chance"),
            hide_index=True,
            column_config={
                "detail": "Detail",
                "cheapest": "Lowest cost group",
                "cheapest_cost": number("Claims per TT$100", format="%.0f"),
                "dearest": "Highest cost group",
                "dearest_cost": number("Claims per TT$100 ", format="%.0f"),
                "real": "Is the gap real?",
            },
            alt="For each detail, the lowest and highest cost groups before "
            f"{TEST_YEAR}, and whether the gap looks real",
        )
    st.caption(
        f"Years before {TEST_YEAR}, without the risk group. The score uses age, region, car value "
        "and use. It does not use gender, marital status, income or occupation: their gaps could "
        "be luck, and using them may not be legal."
    )
with st.expander("What should I be careful about?", icon=":material/info:"):
    st.markdown(
        f"""- **The weights are your choice.** The data cannot say how much cross-selling should matter.
- **"{LET_GO}" is a suggestion.** Offer the fair price first. Legal must review any refusal.
- **Lifetime value is simple.** It assumes {100 * settings.renewal:.0f} in 100 clients renew each year, money next year is worth {100 * settings.discount:.0f}% less, and nothing else changes. Young drivers may get safer with age.
- **Cross-sell value is a rough guess.** The chance of a sale is the share of clients of a similar age who already hold that policy.
- **In this data, clients with several policies are not more loyal.** They renew about as often as others."""
    )
