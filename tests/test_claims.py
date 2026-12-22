import numpy as np
import pandas as pd
import pytest
from faker import Faker

from coral_bay.generator import config
from coral_bay.generator.claims import make_claims
from coral_bay.generator.influx import make_young_influx
from coral_bay.generator.payments import make_payments
from coral_bay.generator.people import make_agents, make_customers
from coral_bay.generator.policies import make_policies
from coral_bay.generator.vehicles import make_vehicles


@pytest.fixture(scope="module")
def data():
    """Build everything once, in the same order as main.py."""
    rng = np.random.default_rng(config.SEED)
    agents = make_agents(rng, Faker())
    customers = make_customers(rng)
    vehicles = make_vehicles(rng, customers)
    new_customers, new_vehicles = make_young_influx(rng, customers, vehicles)
    customers = pd.concat([customers, new_customers], ignore_index=True)
    vehicles = pd.concat([vehicles, new_vehicles], ignore_index=True)
    policies, policy_vehicles, properties = make_policies(
        rng, customers, vehicles, agents, frozenset(new_customers["customer_id"])
    )
    claims = make_claims(rng, policies, policy_vehicles, properties, customers)
    payments = make_payments(rng, policies)
    return policies, policy_vehicles, claims, payments


def test_claim_ids_are_unique(data):
    _, _, claims, _ = data
    assert claims["claim_id"].is_unique


def test_claims_fall_inside_their_policy_term(data):
    policies, _, claims, _ = data
    merged = claims.merge(policies, on="policy_id")
    loss = pd.to_datetime(merged["loss_date"])
    assert (loss >= pd.to_datetime(merged["start_date"])).all()
    assert (loss <= pd.to_datetime(merged["end_date"])).all()
    assert (loss >= pd.Timestamp(config.START_DATE)).all()


def test_reported_after_the_loss(data):
    _, _, claims, _ = data
    assert (
        pd.to_datetime(claims["report_date"]) >= pd.to_datetime(claims["loss_date"])
    ).all()


def test_motor_claims_name_a_vehicle_on_the_policy(data):
    _, policy_vehicles, claims, _ = data
    motor = claims[claims["vehicle_id"].notna()]
    pairs = motor.merge(
        policy_vehicles, on=["policy_id", "vehicle_id"], how="left", indicator=True
    )
    assert (pairs["_merge"] == "both").all()


def test_paid_never_exceeds_claimed(data):
    _, _, claims, _ = data
    paid = claims[claims["status"] == "paid"]
    assert (paid["amount_paid"] <= paid["amount_claimed"]).all()
    assert claims.loc[claims["status"] == "open", "amount_paid"].isna().all()


def test_floods_only_happen_june_to_november(data):
    _, _, claims, _ = data
    months = pd.to_datetime(
        claims.loc[claims["cause"] == "flood", "loss_date"]
    ).dt.month
    assert months.isin(config.FLOOD_MONTHS).all()


def test_motor_loss_ratio_rises_after_the_rate_cut(data):
    """The planted story is in the data: the motor loss ratio is clearly higher in 2026 than 2024."""
    policies, _, claims, _ = data
    motor = policies[policies["line_of_business"] == "motor"]
    claims = claims.merge(motor[["policy_id"]], on="policy_id")
    incurred = claims["amount_paid"].fillna(claims["amount_claimed"])
    by_year = incurred.groupby(pd.to_datetime(claims["loss_date"]).dt.year).sum()

    start, end = pd.to_datetime(motor["start_date"]), pd.to_datetime(motor["end_date"])
    earned = {}
    for year in (2024, 2026):
        lo = start.clip(lower=pd.Timestamp(year, 1, 1))
        hi = end.clip(upper=pd.Timestamp(year + 1, 1, 1))
        earned[year] = (
            motor["annual_premium"] * (hi - lo).dt.days.clip(lower=0) / 365.25
        ).sum()
    assert by_year[2026] / earned[2026] > by_year[2024] / earned[2024] + 0.10


def test_payments_never_exceed_the_premium(data):
    policies, _, _, payments = data
    paid = payments.groupby("policy_id")["amount"].sum()
    premium = policies.set_index("policy_id")["annual_premium"]
    assert (paid <= premium.loc[paid.index] + 0.12).all()
