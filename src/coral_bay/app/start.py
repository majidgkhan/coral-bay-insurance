"""Make sure the app has data before a page tries to show it.

The data is not kept in Git. On a new computer, such as a web host, the app makes it once:
the same made-up customers every time, because the generator starts from a fixed number.
"""

import os
from pathlib import Path
from threading import Lock

import streamlit as st

from coral_bay.app import queries
from coral_bay.generator import main as generator
from coral_bay.warehouse import build as warehouse

_one_at_a_time = Lock()  # two visitors may arrive before the data is ready


def make_data() -> None:
    """Make the raw files and the warehouse. The warehouse appears only when complete."""
    with _one_at_a_time:
        finished = queries.warehouse_path()
        if finished.exists():
            return
        generator.main()
        unfinished = finished.with_suffix(".unfinished")
        unfinished.unlink(missing_ok=True)
        warehouse.build(generator.RAW_DIR, unfinished)
        os.replace(unfinished, finished)


def need_data() -> None:
    """Call at the top of a page. Stops the page if there is no data and none can be made."""
    if queries.warehouse_path().exists():
        return
    if queries.warehouse_path() == Path(queries.DEFAULT_WAREHOUSE):
        with st.spinner(
            "Making the data for the first time. This takes about a minute..."
        ):
            make_data()
        return
    # A path the user chose themselves: do not write there
    st.error(
        "No warehouse found. Run `uv run python -m coral_bay.warehouse.build` first."
    )
    st.stop()
