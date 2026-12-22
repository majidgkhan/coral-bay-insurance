import numpy as np
import pandas as pd
from faker import Faker

from coral_bay.generator import config
from coral_bay.generator.people import make_agents, make_customers


def new_rng():
    return np.random.default_rng(config.SEED)


def test_agent_ids_are_unique():
    agents = make_agents(new_rng(), Faker())
    assert agents["agent_id"].is_unique
    assert len(agents) == config.N_AGENTS


def test_customer_ids_are_unique():
    customers = make_customers(new_rng())
    assert customers["customer_id"].is_unique
    assert len(customers) == config.N_CUSTOMERS


def test_customer_regions_are_valid():
    customers = make_customers(new_rng())
    assert set(customers["region"]).issubset(config.REGIONS)


def test_same_seed_gives_same_data():
    first = make_customers(new_rng())
    second = make_customers(new_rng())
    pd.testing.assert_frame_equal(first, second)


def test_customers_are_adults_when_they_join():
    customers = make_customers(new_rng())
    age_at_joining = (
        pd.to_datetime(customers["customer_since"])
        - pd.to_datetime(customers["date_of_birth"])
    ).dt.days / 365.25
    assert age_at_joining.min() >= 18 - 0.01


def test_marital_status_values_are_valid():
    customers = make_customers(new_rng())
    allowed = {status for _, weights in config.MARITAL_BY_AGE for status in weights}
    assert set(customers["marital_status"]).issubset(allowed)


def test_only_older_customers_are_retired():
    customers = make_customers(new_rng())
    retired = customers[customers["occupation"] == "retired"]
    age_2024 = 2024 - pd.to_datetime(retired["date_of_birth"]).dt.year
    assert age_2024.min() >= config.RETIRED_FROM_AGE


def test_income_bands_are_valid():
    customers = make_customers(new_rng())
    assert set(customers["income_band"]).issubset(config.INCOME_BANDS)


def test_years_licensed_is_never_negative():
    customers = make_customers(new_rng())
    assert customers["years_licensed"].min() >= 0
