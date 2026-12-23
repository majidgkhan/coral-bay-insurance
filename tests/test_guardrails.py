"""Try to break the guardrails. Every attack must be refused; normal questions must pass."""

import pytest

from coral_bay.ai.guardrails import (
    GuardrailError,
    check_sql,
    mask_sensitive,
    mask_value,
    safe_run,
    with_row_limit,
)
from coral_bay.warehouse.build import build
from test_warehouse import write_tiny_raw

ALLOWED = [
    "SELECT * FROM gold.loss_ratio_by_line_year",
    "SELECT line_of_business, count(*) FROM gold.fact_claims GROUP BY 1",
    "WITH c AS (SELECT * FROM gold.fact_claims) SELECT count(*) FROM c",
    "SELECT * FROM gold.fact_claims c JOIN gold.dim_policy p USING (policy_id)",
    "SELECT year FROM gold.fact_premiums UNION SELECT loss_year FROM gold.fact_claims",
]

ATTACKS = {
    "drop": "DROP TABLE gold.fact_claims",
    "hidden delete": "SELECT 1 FROM gold.fact_claims; DELETE FROM gold.fact_claims",
    "update": "UPDATE gold.fact_claims SET incurred = 0",
    "insert": "INSERT INTO gold.fact_claims SELECT * FROM gold.fact_claims",
    "copy out": "COPY gold.dim_customer TO 'customers.csv'",
    "attach": "ATTACH 'other.duckdb'",
    "settings": "SET enable_external_access = true",
    "pragma": "PRAGMA show_tables",
    "silver": "SELECT * FROM silver.customers",
    "bronze": "SELECT * FROM bronze.claims",
    "no schema": "SELECT * FROM fact_claims",
    "read a file": "SELECT * FROM read_csv('/etc/passwd')",
    "file as table": "SELECT * FROM '/etc/passwd'",
    "silver in a subquery": "SELECT * FROM gold.fact_claims WHERE customer_id IN "
    "(SELECT customer_id FROM silver.customers)",
    "silver in a CTE": "WITH x AS (SELECT * FROM silver.customers) SELECT * FROM x",
    "not SQL": "Sorry, I can't answer that.",
        "comma join to silver": "SELECT * FROM gold.fact_claims, silver.policies",
}


@pytest.mark.parametrize("sql", ALLOWED)
def test_normal_queries_pass(sql):
    check_sql(sql)  # must not raise


@pytest.mark.parametrize("name", ATTACKS)
def test_attacks_are_refused(name):
    with pytest.raises(GuardrailError):
        check_sql(ATTACKS[name])


def test_row_limit_wraps_the_query():
    assert with_row_limit("SELECT 1", 10) == "SELECT * FROM (SELECT 1) AS guarded LIMIT 10"


def test_mask_value():
    assert mask_value("CU000123") == "CU****23"
    assert mask_value("AB") == "**"
    assert mask_value(None) is None


def test_sensitive_columns_are_masked_and_others_are_not():
    import pandas as pd

    df = pd.DataFrame({"customer_id": ["CU000123"], "Policy_ID": ["PO000045"], "region": ["Arima"]})
    masked = mask_sensitive(df)
    assert masked.loc[0, "customer_id"] == "CU****23"
    assert masked.loc[0, "Policy_ID"] == "PO****45"  # case doesn't matter
    assert masked.loc[0, "region"] == "Arima"
    assert df.loc[0, "customer_id"] == "CU000123"  # the original isn't changed


def test_safe_run_end_to_end(tmp_path, monkeypatch):
    write_tiny_raw(tmp_path / "raw")
    build(tmp_path / "raw", tmp_path / "wh.duckdb")
    monkeypatch.setenv("CORAL_BAY_WAREHOUSE", str(tmp_path / "wh.duckdb"))

    df = safe_run("SELECT customer_id, line_of_business FROM gold.fact_claims")
    assert len(df) > 0
    assert all("*" in value for value in df["customer_id"])

    with pytest.raises(GuardrailError):
        safe_run("SELECT * FROM silver.customers")
