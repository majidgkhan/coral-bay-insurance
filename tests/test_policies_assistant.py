"""The policy assistant. No test calls a real AI."""

from pathlib import Path

import pytest
import streamlit as st
import yaml
from streamlit.testing.v1 import AppTest

from coral_bay.ai import policies
from coral_bay.ai.policies import answer, cited, fit, load_clauses, search

QUESTIONS = yaml.safe_load(Path("tests/policy_questions.yaml").read_text())
PAGE = str(Path(__file__).parent.parent / "pages" / "5_Policy_assistant.py")


@pytest.fixture
def ai(monkeypatch):
    """Choose what the AI replies, and see what it was sent."""
    sent = {}

    def fake(system, user, provider=None):
        sent.update(system=system, user=user)
        if isinstance(sent["reply"], Exception):
            raise sent["reply"]
        return sent["reply"]

    monkeypatch.setattr(policies, "complete", fake)
    st.cache_data.clear()
    yield sent
    st.cache_data.clear()


def test_every_clause_is_loaded_and_numbered_in_order():
    for policy in ("motor", "home", "commercial_property"):
        numbers = [c.number for c in load_clauses() if c.policy == policy]
        assert numbers == list(range(1, 15))


def test_every_test_question_points_to_a_real_clause():
    names = {(c.policy, c.number) for c in load_clauses()}
    for q in QUESTIONS["tune"] + QUESTIONS["check"]:
        assert (q["policy"], q["clause"]) in names


def test_search_alone_finds_most_held_back_questions():
    found = [
        q["clause"] in [c.number for c in search(q["q"], q["policy"])[:5]]
        for q in QUESTIONS["check"]
    ]
    assert sum(found) >= 13  # of 16


def test_a_short_policy_is_given_whole_and_a_long_one_is_cut():
    ranked = search("I was drunk", "motor")
    assert len(fit(ranked)) == 14
    assert fit(ranked, max_words=60) == ranked[: len(fit(ranked, max_words=60))]
    assert len(fit(ranked, max_words=1)) == 1


def test_a_good_answer_passes_and_shows_its_clause(ai):
    ai["reply"] = "You pay the first TT$3,000 [Motor 8]. Your son is 19 [Motor 1]."
    result = answer("My son is 19. What is the excess?", "motor")
    assert result.status == "answered"
    assert {c.number for c in result.clauses} == {1, 8}
    assert "[Home" not in ai["system"]


@pytest.mark.parametrize(
    "reply, why",
    [
        ("You pay the first TT$3,000.", "which clause"),
        ("You pay the first TT$3,000 [Motor 99].", "not given"),
        ("You pay the first TT$3,000 [Home 8].", "not given"),
        ("You pay the first TT$4,000 [Motor 8].", "4000"),
        ("You pay the first TT$3,000 [Motor 5].", "3000"),  # right number, wrong clause
    ],
)
def test_bad_answers_are_stopped(ai, reply, why):
    ai["reply"] = reply
    result = answer("What is the excess?", "motor")
    assert result.status == "failed check"
    assert why in result.text


def test_citations_are_read_in_any_common_form():
    assert cited("a [Motor 8] b [Commercial property 10, Commercial property 4]") == {
        "Motor 8",
        "Commercial property 10",
        "Commercial property 4",
    }


@pytest.mark.parametrize("question", ["", "  ", "x" * 301])
def test_empty_and_very_long_questions_are_refused(ai, question):
    ai["reply"] = "NOT FOUND"
    with pytest.raises(ValueError, match="1 to 300"):
        answer(question, "motor")


def ask(question):
    page = AppTest.from_file(PAGE).run(timeout=30)
    page.text_input(key="policy_question").set_value(question)
    page.button[-1].click().run(timeout=30)
    assert not page.exception
    return page


def test_page_shows_the_answer_and_its_clause(ai):
    ai["reply"] = "You pay the first TT$3,000 [Motor 8]."
    page = ask("What is the excess?")
    assert [s.value for s in page.subheader] == ["Answer", "What the policy says"]


def test_page_hides_an_answer_that_fails_the_check(ai):
    ai["reply"] = "You pay TT$9,999 [Motor 8]."
    page = ask("What is the excess?")
    assert page.warning[0].title == "The answer did not pass our check"
    assert "You pay TT" not in " ".join(m.value for m in page.markdown[:6])


def test_page_says_when_the_policy_has_no_answer(ai):
    ai["reply"] = "NOT FOUND"
    assert ask("Do you sell life insurance?").info[0].title == "Not in this policy"


def test_page_still_helps_when_the_ai_is_down(ai):
    ai["reply"] = RuntimeError("secret detail")
    page = ask("Is my windscreen covered?")
    assert "secret detail" not in page.error[0].value
    assert any("Motor 5" in m.value for m in page.markdown)
