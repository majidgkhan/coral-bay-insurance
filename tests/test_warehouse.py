from datetime import date

import duckdb
import pandas as pd
import pytest

from coral_bay.warehouse.build import QualityCheckError, build


def write_tiny_raw(raw, claims=None):
    """A tiny, hand-made set of raw files: one customer, one motor and one home policy."""
    raw.mkdir()
    tables = {
        "agents": pd.DataFrame(
            {
                "agent_id": ["AG0001"],
                "name": [" Ann Lee "],
                "branch_region": ["Arima"],
                "channel": ["agent"],
            }
        ),
        "customers": pd.DataFrame(
            {
                "customer_id": ["CU000001"],
                "date_of_birth": [date(1990, 6, 1)],
                "gender": ["F"],
                "marital_status": ["single"],
                "occupation": ["clerical"],
                "income_band": ["5k-10k"],
                "years_licensed": [10],
                "region": ["Arima"],
                "customer_since": [date(2015, 1, 1)],
            }
        ),
        "vehicles": pd.DataFrame(
            {
                "vehicle_id": ["VH000001"],
                "customer_id": ["CU000001"],
                "make": ["Toyota"],
                "model": ["Corolla"],
                "body_type": ["sedan"],
                "year": [2020],
                "vehicle_value": [200_000],
                "usage": ["private"],
            }
        ),
        "policies": pd.DataFrame(
            {
                "policy_id": ["PO0000001", "PO0000002"],
                "renewal_of": [None, None],
                "customer_id": ["CU000001"] * 2,
                "agent_id": ["AG0001"] * 2,
                "line_of_business": ["motor", "home"],
                "property_id": [None, "PR000001"],
                "start_date": [date(2024, 1, 1)] * 2,
                "end_date": [date(2025, 1, 1)] * 2,
                "annual_premium": [7_000.0, 4_500.0],
                "status": ["lapsed"] * 2,
            }
        ),
        "policy_vehicles": pd.DataFrame(
            {
                "policy_id": ["PO0000001"],
                "vehicle_id": ["VH000001"],
                "sum_insured": [200_000.0],
                "premium_share": [7_000.0],
            }
        ),
        "properties": pd.DataFrame(
            {
                "property_id": ["PR000001"],
                "customer_id": ["CU000001"],
                "property_type": ["home"],
                "region": ["Arima"],
                "construction": ["concrete"],
                "flood_zone": ["low"],
                "sum_insured": [1_500_000],
            }
        ),
        "claims": claims
        if claims is not None
        else pd.DataFrame(
            {
                "claim_id": [
                    "CL0000001",
                    "CL0000001",
                ],  # the same claim twice, as a bad extract might send it
                "policy_id": ["PO0000001"] * 2,
                "vehicle_id": ["VH000001"] * 2,
                "loss_date": [date(2024, 3, 1)] * 2,
                "report_date": [date(2024, 3, 5)] * 2,
                "cause": ["collision"] * 2,
                "amount_claimed": [10_000.0] * 2,
                "amount_paid": [9_000.0] * 2,
                "status": ["paid"] * 2,
            }
        ),
        "payments": pd.DataFrame(
            {
                "payment_id": ["PA0000001"],
                "policy_id": ["PO0000001"],
                "payment_date": [date(2024, 1, 1)],
                "amount": [7_000.0],
                "method": ["card"],
            }
        ),
    }
    for name, df in tables.items():
        df.to_parquet(raw / f"{name}.parquet", index=False)


def test_build_creates_all_layers(tmp_path):
    write_tiny_raw(tmp_path / "raw")
    counts = build(tmp_path / "raw", tmp_path / "wh.duckdb")
    assert counts["bronze.claims"] == 2
    assert counts["silver.claims"] == 1  # duplicate removed in silver
    assert counts["gold.fact_claims"] == 1


def test_full_year_policy_earns_its_whole_premium(tmp_path):
    write_tiny_raw(tmp_path / "raw")
    build(tmp_path / "raw", tmp_path / "wh.duckdb")
    with duckdb.connect(str(tmp_path / "wh.duckdb")) as con:
        earned = con.execute(
            "SELECT sum(earned_premium) FROM gold.fact_premiums WHERE policy_id = 'PO0000001' AND year = 2024"
        ).fetchone()[0]
    assert earned == pytest.approx(7_000, rel=0.002)


def test_loss_ratio_view(tmp_path):
    write_tiny_raw(tmp_path / "raw")
    build(tmp_path / "raw", tmp_path / "wh.duckdb")
    with duckdb.connect(str(tmp_path / "wh.duckdb")) as con:
        ratio = con.execute(
            "SELECT loss_ratio FROM gold.loss_ratio_by_line_year WHERE line_of_business = 'motor' AND year = 2024"
        ).fetchone()[0]
    assert float(ratio) == pytest.approx(9_000 / 7_000, rel=0.01)


def test_claim_on_a_missing_policy_fails_the_build(tmp_path):
    orphan = pd.DataFrame(
        {
            "claim_id": ["CL0000009"],
            "policy_id": ["PO9999999"],
            "vehicle_id": [None],
            "loss_date": [date(2024, 3, 1)],
            "report_date": [date(2024, 3, 5)],
            "cause": ["fire"],
            "amount_claimed": [5_000.0],
            "amount_paid": [5_000.0],
            "status": ["paid"],
        }
    )
    write_tiny_raw(tmp_path / "raw", claims=orphan)
    with pytest.raises(QualityCheckError, match="point to nothing"):
        build(tmp_path / "raw", tmp_path / "wh.duckdb")
