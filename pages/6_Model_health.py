"""Model health: are the claims models still working, and what are their limits?"""

from pathlib import Path

import streamlit as st

from coral_bay.app import queries
from coral_bay.risk.frequency import TEST_YEAR
from coral_bay.risk.health import ACT, OK, WATCH, health_check, overall
from coral_bay.risk.severity import load_claims, load_vehicles

CARD = Path("docs/model_card.md")
LABELS = {OK: "✓ OK", WATCH: "● Watch", ACT: "▲ Act"}

st.set_page_config(page_title="Model health", layout="wide")
st.title("Model health: motor claims")
st.caption(
    f"The models learned from the years before {TEST_YEAR}. This compares what they expected in "
    f"{TEST_YEAR} with what happened. All data is synthetic."
)

if not queries.warehouse_path().exists():
    st.error(
        "No warehouse found. Run `uv run python -m coral_bay.warehouse.build` first."
    )
    st.stop()


@st.cache_data(ttl=3600, show_spinner="Checking the models...")
def checked():
    claims, vehicles = load_claims(), load_vehicles()
    past = vehicles[vehicles["year"] < TEST_YEAR]
    if past["claims"].sum() < 100 or not (vehicles["year"] == TEST_YEAR).any():
        return None  # far too few claims to learn from
    return health_check(claims, vehicles)


checks = checked()
if checks is None:
    st.warning(
        f"The models need motor claims from before {TEST_YEAR}, and {TEST_YEAR}."
    )
    st.stop()

status = overall(checks)
flagged = checks[checks["status"] != OK]
if status == OK:
    st.success(
        "Every check is OK.",
        title="The models are healthy",
        icon=":material/check_circle:",
    )
elif status == WATCH:
    st.warning(
        f"The models still work. Keep an eye on: {', '.join(flagged['check'].str.lower())}.",
        title=f"{len(flagged)} of {len(checks)} checks to watch",
        icon=":material/visibility:",
    )
else:
    serious = checks.loc[checks["status"] == ACT, "check"].str.lower()
    st.error(
        f"Do not use the models for new prices until someone reviews: {', '.join(serious)}.",
        title="The models need attention",
        icon=":material/error:",
    )

st.dataframe(
    checks.assign(status=checks["status"].map(LABELS))[
        ["status", "check", "result", "meaning"]
    ],
    hide_index=True,
    height="content",
    column_config={
        "status": "Status",
        "check": "Check",
        "result": f"Result in {TEST_YEAR}",
        "meaning": "The question it answers",
    },
    alt="Every health check with its status and result",
)
st.markdown(
    "**How to read it:** 100 for every 100 expected is perfect. A gap counts only if it is too big "
    "to be luck. Then 5% means Watch and 10% means Act."
)

with st.expander("Read the model card", icon=":material/description:"):
    # Headings one size down, so they sit under the page title
    st.markdown(CARD.read_text().replace("\n## ", "\n#### ")[2:].replace("$", "\\$"))
