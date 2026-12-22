import numpy as np
import pandas as pd

from coral_bay.generator import config
from coral_bay.generator.people import make_customers
from coral_bay.generator.vehicles import make_vehicles


def build():
    rng = np.random.default_rng(config.SEED)
    customers = make_customers(rng)
    return customers, make_vehicles(rng, customers)


def test_vehicle_ids_are_unique():
    _, vehicles = build()
    assert vehicles["vehicle_id"].is_unique


def test_every_owner_is_a_customer():
    customers, vehicles = build()
    assert set(vehicles["customer_id"]).issubset(set(customers["customer_id"]))


def test_no_customer_has_more_than_three_vehicles():
    _, vehicles = build()
    assert vehicles["customer_id"].value_counts().max() <= 3


def test_years_and_values_are_sensible():
    _, vehicles = build()
    assert (
        vehicles["year"]
        .between(config.VALUE_YEAR - config.MAX_VEHICLE_AGE, config.VALUE_YEAR)
        .all()
    )
    assert (vehicles["vehicle_value"] > 0).all()


def test_young_drivers_own_some_expensive_cars():
    """The planted story needs drivers under 25 with vehicles worth over TT$250k."""
    customers, vehicles = build()
    merged = vehicles.merge(customers, on="customer_id")
    age = config.VALUE_YEAR - pd.to_datetime(merged["date_of_birth"]).dt.year
    risky = merged[
        (age < config.YOUNG_DRIVER_AGE) & (merged["vehicle_value"] > 250_000)
    ]
    assert len(risky) >= 50


def test_same_seed_gives_same_vehicles():
    _, first = build()
    _, second = build()
    pd.testing.assert_frame_equal(first, second)
