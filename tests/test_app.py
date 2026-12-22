from pathlib import Path

from streamlit.testing.v1 import AppTest

from coral_bay.warehouse.build import build
from test_warehouse import write_tiny_raw

APP = str(Path(__file__).parent.parent / "streamlit_app.py")


def test_overview_page_runs_without_errors(tmp_path, monkeypatch):
    write_tiny_raw(tmp_path / "raw")
    build(tmp_path / "raw", tmp_path / "wh.duckdb")
    monkeypatch.setenv("CORAL_BAY_WAREHOUSE", str(tmp_path / "wh.duckdb"))

    app = AppTest.from_file(APP).run(timeout=30)

    assert not app.exception
    assert app.title[0].value.startswith("Coral Bay")
    assert (
        app.metric[2].value == "78.3"
    )  # 9,000 incurred / 11,500 earned (motor + home)


def test_missing_warehouse_shows_a_helpful_message(tmp_path, monkeypatch):
    monkeypatch.setenv("CORAL_BAY_WAREHOUSE", str(tmp_path / "missing.duckdb"))
    app = AppTest.from_file(APP).run(timeout=30)
    assert "No warehouse found" in app.error[0].value
