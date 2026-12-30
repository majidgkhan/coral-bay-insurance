"""The app makes its own data on a computer that has none."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from coral_bay.app import queries, start

ASK = str(Path(__file__).parent.parent / "pages" / "1_Ask_the_data.py")
POLICY = str(Path(__file__).parent.parent / "pages" / "5_Policy_assistant.py")


@pytest.fixture
def empty(tmp_path, monkeypatch):
    """A computer with no data, where making it is quick and is counted."""
    made = []

    def build(raw_dir, warehouse):
        warehouse.parent.mkdir(parents=True, exist_ok=True)
        warehouse.write_text("half")
        if made.append("built") or build.fails:
            raise RuntimeError("stopped half way")

    build.fails = False
    monkeypatch.delenv("CORAL_BAY_WAREHOUSE", raising=False)
    monkeypatch.setattr(queries, "DEFAULT_WAREHOUSE", tmp_path / "wh.duckdb")
    monkeypatch.setattr(
        start, "generator", SimpleNamespace(main=lambda: None, RAW_DIR=tmp_path)
    )
    monkeypatch.setattr(start, "warehouse", SimpleNamespace(build=build))
    return SimpleNamespace(made=made, build=build, path=tmp_path / "wh.duckdb")


def test_the_data_is_made_once(empty):
    start.make_data()
    start.make_data()
    assert empty.made == ["built"]
    assert empty.path.exists()


def test_a_half_made_warehouse_is_never_used(empty):
    empty.build.fails = True
    with pytest.raises(RuntimeError):
        start.make_data()
    assert not empty.path.exists()
    empty.build.fails = False
    start.make_data()
    assert empty.path.exists()


@pytest.fixture
def no_keys(monkeypatch):
    for key in (
        "GROQ_API_KEY",
        "GEMINI_API_KEY",
        "OPENROUTER_API_KEY",
        "GITHUB_MODELS_TOKEN",
    ):
        monkeypatch.setenv(key, "")


def test_ask_the_data_says_the_ai_is_off(no_keys, tmp_path, monkeypatch):
    (tmp_path / "wh.duckdb").touch()
    monkeypatch.setenv("CORAL_BAY_WAREHOUSE", str(tmp_path / "wh.duckdb"))
    page = AppTest.from_file(ASK).run(timeout=30)
    assert not page.exception
    assert "switched off" in page.info[0].proto.title
    assert not page.text_input


def test_the_policy_assistant_still_finds_clauses(no_keys):
    page = AppTest.from_file(POLICY).run(timeout=30)
    page.text_input(key="policy_question").set_value("Is theft covered?")
    page.button[-1].click().run(timeout=30)
    assert not page.exception
    assert "switched off" in page.info[0].proto.title
    assert len(page.markdown) > 2
