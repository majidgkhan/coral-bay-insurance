"""Young drivers in high-value cars who joined after the January 2025 rate cut."""

from datetime import date, timedelta

import numpy as np
import pandas as pd

from coral_bay.generator import config
from coral_bay.generator.people import weighted_choice


def make_young_influx(rng: np.random.Generator, customers, vehicles):
    """New customers aged 18 to 23 in the segment regions, each with one newer, valuable car."""
    rows = []
    for year, n in config.YOUNG_INFLUX.items():
        since = [
            date(year, 1, 1) + timedelta(days=int(d)) for d in rng.integers(0, 365, n)
        ]
        ages = rng.integers(18, 24, n)
        dob = [
            s - timedelta(days=int(a * 365.25 + rng.integers(0, 365)))
            for s, a in zip(since, ages)
        ]
        rows.append(pd.DataFrame({"date_of_birth": dob, "customer_since": since}))
    new = pd.concat(rows, ignore_index=True)
    n = len(new)
    first = len(customers) + 1
    regions = {r: config.REGIONS[r] for r in config.SEGMENT_REGIONS}

    new_customers = pd.DataFrame(
        {
            "customer_id": [f"CU{i:06d}" for i in range(first, first + n)],
            "date_of_birth": new["date_of_birth"],
            "gender": weighted_choice(rng, {"F": 30, "M": 70}, n),
            "marital_status": weighted_choice(
                rng, {"single": 90, "common-law": 7, "married": 3}, n
            ),
            "occupation": weighted_choice(
                rng,
                {
                    "student": 30,
                    "sales and service": 30,
                    "skilled trade": 20,
                    "professional": 20,
                },
                n,
            ),
            "income_band": weighted_choice(
                rng, {"under 5k": 35, "5k-10k": 40, "10k-20k": 20, "20k-35k": 5}, n
            ),
            "years_licensed": rng.integers(0, 4, n),
            "region": weighted_choice(rng, regions, n),
            "customer_since": new["customer_since"],
        }
    )

    by_model = {m[1]: m for m in config.VEHICLE_MODELS}
    picks = rng.choice(config.INFLUX_MODELS, size=n)
    age = rng.integers(0, 4, n)
    value = (
        np.array([by_model[p][3] for p in picks])
        * config.DEPRECIATION_PER_YEAR**age
        * rng.lognormal(0, 0.1, n)
    )
    first_vehicle = len(vehicles) + 1
    new_vehicles = pd.DataFrame(
        {
            "vehicle_id": [
                f"VH{i:06d}" for i in range(first_vehicle, first_vehicle + n)
            ],
            "customer_id": new_customers["customer_id"],
            "make": [by_model[p][0] for p in picks],
            "model": picks,
            "body_type": [by_model[p][2] for p in picks],
            "year": config.VALUE_YEAR - age,
            "vehicle_value": (np.round(value / 1000) * 1000).astype(int),
            "usage": "private",
        }
    )
    return new_customers, new_vehicles
