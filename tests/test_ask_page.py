"""The Ask the data page, with the LLM replaced by a fixed reply (no API key, no cost)."""

from pathlib import Path

import pytest

import streamlit as st
from streamlit.testing.v1 import AppTest

import coral_bay.ai.ask
from coral_bay.ai.guardrails import GuardrailError
from coral_bay.warehouse.build import build
from test_warehouse import write_tiny_raw

PAGE = str(Path(__file__).parent.parent / "pages" / "1_Ask_the_data.py")


def page_with_reply(tmp_path, monkeypatch, reply: str) -> AppTest:
    write_tiny_raw(tmp_path / "raw")
    build(tmp_path / "raw", tmp_path / "wh.duckdb")
    monkeypatch.setenv("CORAL_BAY_WAREHOUSE", str(tmp_path / "wh.duckdb"))
    monkeypatch.setattr(coral_bay.ai.ask, "complete", lambda system, user, provider=None: reply)
    st.cache_data.clear()  # each test must call the (fake) LLM, not reuse an earlier answer
    app = AppTest.from_file(PAGE).run(timeout=30)
    app.text_input(key="question").input("anything")
    ask_button = next(b for b in app.button if b.label == "Ask")
    ask_button.click().run(timeout=30)
    return app


def test_answer_shows_table_and_sql(tmp_path, monkeypatch):
    sql = "SELECT line_of_business, year, loss_ratio FROM gold.loss_ratio_by_line_year"
    app = page_with_reply(tmp_path, monkeypatch, sql)
    assert not app.exception
    assert not app.error
    assert len(app.dataframe) == 1
    assert sql in app.code[0].value


def test_unsafe_sql_is_refused_on_the_page(tmp_path, monkeypatch):
    app = page_with_reply(tmp_path, monkeypatch, "SELECT * FROM silver.customers")
    assert not app.exception
    assert "Refused by the guardrails" in app.error[0].value
    assert len(app.dataframe) == 0


def test_a_database_error_gets_one_retry(tmp_path, monkeypatch):
    """The model misspells a table; it sees the error and fixes it on the second try."""
    write_tiny_raw(tmp_path / "raw")
    build(tmp_path / "raw", tmp_path / "wh.duckdb")
    monkeypatch.setenv("CORAL_BAY_WAREHOUSE", str(tmp_path / "wh.duckdb"))
    replies = iter(
        [
            "SELECT * FROM gold.loss_loss_ratio_by_line_year",
            "SELECT * FROM gold.loss_ratio_by_line_year",
        ]
    )
    prompts = []

    def fake_complete(system, user, provider=None):
        prompts.append(user)
        return next(replies)

    monkeypatch.setattr(coral_bay.ai.ask, "complete", fake_complete)
    sql, df = coral_bay.ai.ask.ask("split of line of business by year")
    assert sql == "SELECT * FROM gold.loss_ratio_by_line_year"
    assert len(df) > 0
    assert "does not exist" in prompts[1]  # the model was shown the error


def test_guardrail_refusals_are_not_retried(tmp_path, monkeypatch):
    write_tiny_raw(tmp_path / "raw")
    build(tmp_path / "raw", tmp_path / "wh.duckdb")
    monkeypatch.setenv("CORAL_BAY_WAREHOUSE", str(tmp_path / "wh.duckdb"))
    calls = []
    monkeypatch.setattr(
        coral_bay.ai.ask,
        "complete",
        lambda system, user, provider=None: calls.append(user) or "SELECT * FROM silver.customers",
    )
    with pytest.raises(GuardrailError):
        coral_bay.ai.ask.ask("anything")
    assert len(calls) == 1
