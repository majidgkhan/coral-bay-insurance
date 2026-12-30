"""Ask the data: type a question, get a chart, the numbers and the SQL the AI wrote."""

import time

import streamlit as st

from coral_bay.ai.ask import ask
from coral_bay.ai.charts import chart_data, choose_chart
from coral_bay.ai.guardrails import GuardrailError
from coral_bay.ai.llm import available_providers
from coral_bay.app.start import need_data

st.set_page_config(page_title="Ask the data", layout="wide")
st.title("Ask the data")
st.caption(
    "Ask a question in plain English. An AI writes the SQL; guardrails check it before it "
    "runs on the gold layer, read-only. Customer IDs are masked. All data is synthetic."
)

need_data()

if not available_providers():
    st.info(
        "Answers come from an AI service, and this copy of the app is not connected to one. "
        "Every other page works.",
        title="The AI is switched off here",
        icon=":material/power_off:",
    )
    st.stop()

EXAMPLES = [
    "What is the loss ratio by line and year?",
    "What is claim frequency for motor by year?",
    "Which agents have the shortest average report lag?",
    "What share of 2026 policies were new business, by line?",
]


@st.cache_data(ttl=3600, show_spinner=False)
def cached_ask(question: str):
    """Same question within an hour: reuse the answer instead of paying for another LLM call."""
    start = time.perf_counter()
    sql, df = ask(question)
    return sql, df, time.perf_counter() - start


st.write("Try one:")
cols = st.columns(len(EXAMPLES))
for col, example in zip(cols, EXAMPLES):
    if col.button(example, width="stretch"):
        st.session_state["question"] = example

with st.form("ask"):
    question = st.text_input("Your question", key="question")
    submitted = st.form_submit_button("Ask")

if question.strip():
    try:
        with st.spinner("Writing and checking the SQL..."):
            sql, df, seconds = cached_ask(question.strip())
    except GuardrailError as error:
        st.error(f"Refused by the guardrails: {error}")
        st.stop()
    except Exception as error:  # the AI service is down, busy or misconfigured
        st.error(f"Couldn't answer that: {type(error).__name__}: {error}")
        st.stop()

    if df.empty:
        st.warning("The query ran but returned no rows. Try rewording the question.")
    else:
        spec = choose_chart(df)
        if spec.kind == "metric":
            st.metric(spec.y[0].replace("_", " ").capitalize(), f"{df[spec.y[0]].iloc[0]:,.4g}")
        elif spec.kind in ("line", "bar"):
            measure = spec.y[0]
            if len(spec.y) > 1:  # several numbers per row: choose which one to chart
                measure = st.selectbox("Chart", spec.y, format_func=lambda c: c.replace("_", " "))
            data = chart_data(df, spec, measure)
            if spec.kind == "line":
                st.line_chart(data)
            else:
                st.bar_chart(data)
        st.dataframe(df, hide_index=True, width="stretch")

    with st.expander("SQL the AI wrote", expanded=False):
        st.code(sql, language="sql")
    st.caption(f"{len(df)} rows · answered in {seconds:.1f} s · cached for an hour")
