"""Price calculator: the expected claims cost of any motor customer."""

import streamlit as st

from coral_bay.app import queries
from coral_bay.risk.frequency import RISK_AGE, RISK_VALUE, TEST_YEAR, add_bands
from coral_bay.risk.severity import estimate, fit_models, load_claims, load_vehicles

st.set_page_config(page_title="Price calculator", layout="wide")
st.title("Price calculator: motor")
st.caption(
    "Choose a driver and a car to see what their claims are expected to cost in a year. "
    "This is an estimate of claims cost, not a quote. All data is synthetic."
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
    if past["claims"].sum() < 100:
        return None  # far too few claims to learn from
    seen = past[["age_band", "value_band", "region", "usage", "exposure"]]
    return fit_models(load_claims(), vehicles), seen


found = trained()
if found is None:
    st.warning(f"The models need more motor claims from before {TEST_YEAR}.")
    st.stop()
models, seen = found

inputs, results = st.columns([1, 2], gap="large")
with inputs:
    age = st.slider("Driver's age", 18, 80, 22, key="age")
    value = st.slider(
        "Car value (TT$)", 20_000, 900_000, 350_000, 10_000, format="%,d", key="value"
    )
    regions = sorted(seen["region"].unique())
    start = regions.index("Chaguanas") if "Chaguanas" in regions else 0
    region = st.selectbox("Region", regions, index=start, key="region")
    usage = st.segmented_control(
        "Use",
        sorted(seen["usage"].unique(), reverse=True),
        default="private",
        required=True,
        format_func=str.capitalize,
        key="usage",
    )

result = estimate(models, age, value, region, usage)
with results:
    st.metric(
        "Expected claims cost per year (TT$)",
        f"{result['pure_premium']:,.0f}",
        border=True,
        help="The pure premium: claims per year x average cost per claim.",
    )
    with st.container(horizontal=True):
        st.metric(
            "Claims per 100 years insured",
            f"{100 * result['claims_per_year']:.1f}",
            border=True,
        )
        st.metric(
            "Average cost per claim (TT$)",
            f"{result['cost_per_claim']:,.0f}",
            border=True,
            help="Declined claims are included, at a cost of 0.",
        )
    if result["risk_group"]:
        st.warning(
            f"This driver is in the risk group: under {RISK_AGE}, with a car worth "
            f"TT\\${RISK_VALUE:,} or more, in a high-risk region."
        )

    # How much the models have seen of people like this
    bands = add_bands(seen.iloc[:1].assign(driver_age=age, sum_insured=float(value)))
    alike = seen[
        (seen["age_band"] == bands["age_band"].iloc[0])
        & (seen["value_band"] == bands["value_band"].iloc[0])
        & (seen["region"] == region)
        & (seen["usage"] == usage)
    ]
    years = alike["exposure"].sum()
    note = f"The models learned from {years:,.0f} vehicle-years of similar customers."
    if years < 30:
        note += " That is very few, so treat this estimate with extra care."
    st.caption(note)

st.info(
    "A real price would also cover expenses, large losses, profit and tax. The models "
    f"learned from the years before {TEST_YEAR} and do not allow for rising claim costs."
)
