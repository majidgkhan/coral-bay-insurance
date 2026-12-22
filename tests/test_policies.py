import numpy as np
import pandas as pd
import pytest
from faker import Faker

from coral_bay.generator import config
from coral_bay.generator.people import make_agents, make_customers
from coral_bay.generator.policies import make_policies, motor_premium
from coral_bay.generator.vehicles import make_vehicles


@pytest.fixture(scope="module")
def data():
    """Build everything once and share it across the tests in this file."""
    rng = np.random.default_rng(config.SEED)
    agents = make_agents(rng, Faker())
    customers = make_customers(rng)
    vehicles = make_vehicles(rng, customers)
    policies, policy_vehicles, properties = make_policies(
        rng, customers, vehicles, agents
    )
    return policies, policy_vehicles, properties


def test_policy_ids_are_unique(data):
    policies, _, _ = data
    assert policies["policy_id"].is_unique


def test_about_25k_terms_a_year(data):
    policies, _, _ = data
    per_year = pd.to_datetime(policies["start_date"]).dt.year.value_counts()
    assert per_year.between(22_000, 28_000).all()


def test_renewal_rate_is_about_80_percent(data):
    policies, _, _ = data
    finished = policies[policies["status"].isin(["renewed", "lapsed"])]
    rate = (finished["status"] == "renewed").mean()
    assert 0.75 < rate < 0.85


def test_every_motor_policy_covers_a_vehicle(data):
    policies, policy_vehicles, _ = data
    motor_ids = set(policies.loc[policies["line_of_business"] == "motor", "policy_id"])
    assert motor_ids == set(policy_vehicles["policy_id"])


def test_property_policies_point_to_a_property(data):
    policies, _, properties = data
    prop = policies[policies["line_of_business"] != "motor"]
    assert prop["property_id"].isin(properties["property_id"]).all()


def test_every_policy_has_a_positive_premium(data):
    policies, _, _ = data
    assert (policies["annual_premium"] > 0).all()


def test_motor_rate_cut_is_10_percent():
    """The same risk costs 10% less from January 2025."""
    args = dict(
        sum_insured=np.array([300_000.0, 300_000.0]),
        driver_age=np.array([40, 40]),
        years_licensed=np.array([20, 20]),
        region=np.array(["Arima", "Arima"]),
        commercial=np.array([False, False]),
        start_date=np.array(["2024-06-01", "2025-06-01"], dtype="datetime64[D]"),
    )
    before, after = motor_premium(**args)
    assert after == pytest.approx(before * 0.90)
