"""Policy assistant: ask what a policy covers, and see the clauses behind the answer."""

import streamlit as st

from coral_bay.ai.llm import available_providers
from coral_bay.ai.policies import (
    MAX_QUESTION,
    answer,
    load_clauses,
    policy_title,
    search,
)

EXAMPLES = {
    "motor": [
        "Can my 19 year old son drive my car?",
        "I left the keys in the car and it was stolen. Am I covered?",
        "How much do I pay first after a crash?",
    ],
    "home": [
        "Will you pay for a hotel while my house is repaired?",
        "We are going abroad for three months. Are we still covered?",
        "What is the excess for hurricane damage?",
    ],
    "commercial_property": [
        "My cashier stole from the shop. Is that covered?",
        "Do you pay for lost sales while we are closed?",
        "How must I store my stock in case of a flood?",
    ],
}

st.set_page_config(page_title="Policy assistant")
st.title("Policy assistant")
st.caption(
    "Ask what a policy covers. An AI answers using only the policy's own words, and shows the "
    "clauses it used. The policies are made up. This is not a decision on a claim."
)


@st.cache_data(ttl=3600, max_entries=200, show_spinner="Reading the policy...")
def cached_answer(question: str, policy: str):
    return answer(question, policy)


def show(clauses) -> None:
    for clause in clauses:
        with st.container(border=True):
            st.markdown(f"**{clause.name}: {clause.title}**")
            st.markdown(clause.text.replace("$", "\\$"))


def use(example: str) -> None:
    st.session_state["policy_question"] = example


policy = st.segmented_control(
    "Which policy?",
    sorted({c.policy for c in load_clauses()}, reverse=True),
    default="motor",
    required=True,
    format_func=policy_title,
    key="policy",
)
st.markdown("Try one:")
for example in EXAMPLES[policy]:
    st.button(example, on_click=use, args=(example,), type="tertiary")

with st.form("ask_policy"):
    question = st.text_input(
        "Your question", key="policy_question", max_chars=MAX_QUESTION
    )
    st.form_submit_button("Ask", type="primary")
st.caption(
    "Your question goes to an outside AI service. Do not type names, policy numbers or other "
    "personal details."
)

if question.strip():
    if not available_providers():
        st.info(
            "This copy of the app is not connected to an AI service. These clauses are the "
            "closest matches to your words.",
            title="The AI is switched off here",
            icon=":material/power_off:",
        )
        show(search(question, policy)[:3])
        st.stop()
    try:
        found = cached_answer(question.strip(), policy)
    except Exception as error:  # the AI service is down, busy or has no key
        st.error(
            f"The AI could not answer ({type(error).__name__}). These clauses are the closest "
            "matches to your words.",
            title="No answer right now",
        )
        show(search(question, policy)[:3])
        st.stop()

    if found.status == "answered":
        st.subheader("Answer")
        st.markdown(found.text.replace("$", "\\$"))
        st.subheader("What the policy says")
        show(found.clauses)
    else:
        if found.status == "not found":
            st.info(
                f"The {policy_title(policy).lower()} policy does not seem to answer this. Ask a "
                "member of staff.",
                title="Not in this policy",
            )
        else:
            st.warning(
                f"The AI gave an answer, but we are not showing it because {found.text}.",
                title="The answer did not pass our check",
            )
        with st.expander("The closest clauses"):
            show(found.clauses)

with st.expander(f"Read the whole {policy_title(policy).lower()} policy"):
    show(c for c in load_clauses() if c.policy == policy)
