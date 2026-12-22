"""Generate Coral Bay's agents and customers."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
from faker import Faker

from coral_bay.generator import config


def weighted_choice(rng: np.random.Generator, options: dict, size: int) -> np.ndarray:
    """Pick `size` values from `options`, using its values as weights."""
    names = list(options)
    weights = np.array(list(options.values()), dtype=float)
    return rng.choice(names, size=size, p=weights / weights.sum())


def add_years(day: date, years: int) -> date:
    """Return the same calendar day `years` later (29 Feb becomes 28 Feb)."""
    try:
        return day.replace(year=day.year + years)
    except ValueError:
        return day.replace(year=day.year + years, day=28)


def marital_status_for(rng: np.random.Generator, age: int) -> str:
    """Pick a marital status using the weights for this age group."""
    for max_age, weights in config.MARITAL_BY_AGE:
        if age < max_age:
            return str(weighted_choice(rng, weights, 1)[0])
    raise ValueError(f"No marital status weights for age {age}")


def occupations_for(rng: np.random.Generator, ages: np.ndarray) -> np.ndarray:
    """Working-age occupations, with most young people students and most older people retired."""
    n = len(ages)
    occupation = weighted_choice(rng, config.OCCUPATIONS, n).astype(object)
    young = (ages < config.STUDENT_UNDER_AGE) & (rng.random(n) < 0.6)
    older = (ages >= config.RETIRED_FROM_AGE) & (rng.random(n) < 0.7)
    occupation[young] = "student"
    occupation[older] = "retired"
    return occupation


def income_band_for(rng: np.random.Generator, occupation: str) -> str:
    """Pick a monthly income band using the weights for this occupation."""
    weights = np.array(config.INCOME_BY_OCCUPATION[occupation], dtype=float)
    return str(rng.choice(config.INCOME_BANDS, p=weights / weights.sum()))


def make_agents(rng: np.random.Generator, fake: Faker) -> pd.DataFrame:
    """One row per agent or broker."""
    n = config.N_AGENTS
    return pd.DataFrame(
        {
            "agent_id": [f"AG{i:04d}" for i in range(1, n + 1)],
            "name": [fake.name() for _ in range(n)],
            "branch_region": weighted_choice(rng, config.REGIONS, n),
            "channel": weighted_choice(rng, config.CHANNELS, n),
        }
    )


def make_customers(rng: np.random.Generator) -> pd.DataFrame:
    """One row per policyholder."""
    n = config.N_CUSTOMERS

    # Ages at the start of 2024: centred on 45, between 18 and 80
    ages = np.clip(rng.normal(45, 14, size=n).round(), 18, 80).astype(int)
    birth_days = rng.integers(0, 365, size=n)
    dates_of_birth = [
        date(config.START_DATE.year - int(age) - 1, 1, 1) + timedelta(days=int(d))
        for age, d in zip(ages, birth_days)
    ]

    # Customer since: any date from 2010 to the end of 2026, but not before age 18
    first_day = date(2010, 1, 1)
    span = (config.END_DATE - first_day).days
    since_offsets = rng.integers(0, span, size=n)
    customer_since = [
        max(first_day + timedelta(days=int(off)), add_years(dob, 18))
        for off, dob in zip(since_offsets, dates_of_birth)
    ]

    marital_status = [marital_status_for(rng, int(age)) for age in ages]
    occupation = occupations_for(rng, ages)
    income_band = [income_band_for(rng, occ) for occ in occupation]

    # Driving experience: most people get a licence between 17 and 25
    licence_age = np.clip(17 + rng.exponential(3, size=n), 17, 40).astype(int)
    years_licensed = np.maximum(ages - licence_age, 0)

    return pd.DataFrame(
        {
            "customer_id": [f"CU{i:06d}" for i in range(1, n + 1)],
            "date_of_birth": dates_of_birth,
            "gender": weighted_choice(rng, config.GENDERS, n),
            "marital_status": marital_status,
            "occupation": occupation.astype(str),
            "income_band": income_band,
            "years_licensed": years_licensed,
            "region": weighted_choice(rng, config.REGIONS, n),
            "customer_since": customer_since,
        }
    )
