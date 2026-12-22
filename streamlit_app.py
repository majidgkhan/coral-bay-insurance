"""Coral Bay Insurance: executive overview.

Run with:  uv run streamlit run streamlit_app.py
"""

import streamlit as st

from coral_bay.app import queries

st.set_page_config(page_title="Coral Bay executive overview", layout="wide")
st.title("Coral Bay Insurance: executive overview")
st.caption("Fictional insurer. All data is synthetic.")

if not queries.warehouse_path().exists():
    st.error(
        "No warehouse found. Run `uv run python -m coral_bay.warehouse.build` first."
    )
    st.stop()


# Cache results for 10 minutes so the page stays fast without holding a connection open
years = st.cache_data(ttl=600)(queries.years)
kpis = st.cache_data(ttl=600)(queries.kpis)
loss_ratio_by_line_year = st.cache_data(ttl=600)(queries.loss_ratio_by_line_year)
claims_by_month = st.cache_data(ttl=600)(queries.claims_by_month)

available = years()
year = st.sidebar.selectbox("Year", available)

# Headline numbers, compared with the year before when there is one
now = kpis(year)
before = kpis(year - 1) if year - 1 in available else None


def change(key: str, scale: float = 1.0) -> str | None:
    if not before or now[key] is None or before[key] is None:
        return None
    return f"{(now[key] - before[key]) * scale:+,.1f}"


cols = st.columns(4)
cols[0].metric(
    "Earned premium (TT$ m)",
    f"{now['earned_premium'] / 1e6:,.1f}",
    change("earned_premium", 1e-6),
)
cols[1].metric(
    "Incurred claims (TT$ m)",
    f"{now['incurred'] / 1e6:,.1f}",
    change("incurred", 1e-6),
    delta_color="inverse",
)
cols[2].metric(
    "Loss ratio (%)",
    "n/a" if now["loss_ratio"] is None else f"{now['loss_ratio'] * 100:.1f}",
    change("loss_ratio", 100),
    delta_color="inverse",
)
cols[3].metric("Claims", f"{now['claims']:,}", change("claims"), delta_color="inverse")

lr = loss_ratio_by_line_year()
left, right = st.columns(2)
with left:
    st.subheader("Loss ratio by line (%)")
    chart = lr.assign(loss_ratio=lr["loss_ratio"] * 100).pivot(
        index="year", columns="line_of_business", values="loss_ratio"
    )
    st.line_chart(chart)
with right:
    st.subheader("Earned premium by line (TT$ m)")
    chart = lr.assign(earned=lr["earned_premium"] / 1e6).pivot(
        index="year", columns="line_of_business", values="earned"
    )
    st.bar_chart(chart)

st.subheader("Claims reported by month")
monthly = claims_by_month()
st.line_chart(
    monthly.pivot(index="month", columns="line_of_business", values="claims").fillna(0)
)

with st.expander("Loss ratio table"):
    st.dataframe(lr, hide_index=True)
