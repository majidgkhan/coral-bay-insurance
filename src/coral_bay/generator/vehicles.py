"""Generate Coral Bay's vehicles."""

import numpy as np
import pandas as pd

from coral_bay.generator import config
from coral_bay.generator.people import weighted_choice


def pick_models(rng: np.random.Generator, young: np.ndarray) -> np.ndarray:
    """Pick a model index for each vehicle; young owners favour performance cars."""
    weights = np.array([m[4] for m in config.VEHICLE_MODELS], dtype=float)
    performance = np.array([m[5] for m in config.VEHICLE_MODELS])
    young_weights = np.where(
        performance, weights * config.YOUNG_PERFORMANCE_BOOST, weights
    )

    picks = np.empty(len(young), dtype=int)
    for is_young, w in ((False, weights), (True, young_weights)):
        rows = young == is_young
        picks[rows] = rng.choice(len(w), size=rows.sum(), p=w / w.sum())
    return picks


def make_vehicles(rng: np.random.Generator, customers: pd.DataFrame) -> pd.DataFrame:
    """Give each customer 0 to 3 vehicles."""
    counts = weighted_choice(rng, config.VEHICLES_PER_CUSTOMER, len(customers)).astype(
        int
    )
    owners = customers.loc[customers.index.repeat(counts)].reset_index(drop=True)
    n = len(owners)

    owner_age = (
        config.VALUE_YEAR - pd.to_datetime(owners["date_of_birth"]).dt.year.to_numpy()
    )
    models = pick_models(rng, owner_age < config.YOUNG_DRIVER_AGE)
    make, model, body_type, new_price, _, _ = (
        np.array(col, dtype=object) for col in zip(*config.VEHICLE_MODELS)
    )

    # Older cars are common because of the foreign-used import market
    vehicle_age = np.minimum(
        rng.exponential(6, size=n).astype(int), config.MAX_VEHICLE_AGE
    )
    noise = rng.lognormal(0, 0.10, size=n)
    value = (
        new_price[models].astype(float)
        * config.DEPRECIATION_PER_YEAR**vehicle_age
        * noise
    )

    body = body_type[models]
    commercial_chance = np.array(
        [config.COMMERCIAL_SHARE.get(b, config.COMMERCIAL_SHARE_OTHER) for b in body]
    )
    usage = np.where(rng.random(n) < commercial_chance, "commercial", "private")

    return pd.DataFrame(
        {
            "vehicle_id": [f"VH{i:06d}" for i in range(1, n + 1)],
            "customer_id": owners["customer_id"],
            "make": make[models].astype(str),
            "model": model[models].astype(str),
            "body_type": body.astype(str),
            "year": config.VALUE_YEAR - vehicle_age,
            "vehicle_value": (np.round(value / 1000) * 1000).astype(int),
            "usage": usage,
        }
    )
