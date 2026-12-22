"""Generate Coral Bay's policies, the vehicles on them, and insured properties."""

from datetime import date, timedelta

import numpy as np
import pandas as pd

from coral_bay.generator import config
from coral_bay.generator.people import add_years, weighted_choice

AS_AT = config.END_DATE  # policy status is shown as at this date
PROPERTY_LINES = ("home", "commercial property")


def random_dates(rng: np.random.Generator, year: int, size: int) -> list[date]:
    """Random days within one calendar year."""
    first = date(year, 1, 1)
    days = (date(year + 1, 1, 1) - first).days
    return [first + timedelta(days=int(d)) for d in rng.integers(0, days, size)]


def age_factor(age: np.ndarray) -> np.ndarray:
    """Look up the driver age factor for each age."""
    factor = np.ones(len(age))
    for upper in reversed(config.DRIVER_AGE_FACTORS):
        factor[age < upper[0]] = upper[1]
    return factor


def motor_premium(
    sum_insured: np.ndarray,
    driver_age: np.ndarray,
    years_licensed: np.ndarray,
    region: np.ndarray,
    commercial: np.ndarray,
    start_date: np.ndarray,
) -> np.ndarray:
    """Premium Coral Bay charges for each vehicle, using its rating factors."""
    region_factor = np.array([config.MOTOR_REGION_FACTORS.get(r, 1.0) for r in region])
    premium = (
        sum_insured
        * config.MOTOR_BASE_RATE
        * age_factor(driver_age)
        * np.where(
            years_licensed < config.NEW_DRIVER_YEARS, config.NEW_DRIVER_FACTOR, 1.0
        )
        * region_factor
        * np.where(commercial, config.COMMERCIAL_USE_FACTOR, 1.0)
        * np.where(
            start_date >= np.datetime64(config.RATE_CUT_DATE),
            config.MOTOR_RATE_CUT,
            1.0,
        )
    )
    return np.round(np.maximum(premium, config.MOTOR_MIN_PREMIUM), 2)


def make_terms(
    rng: np.random.Generator, customers, vehicles, agents, priority_ids=frozenset()
) -> pd.DataFrame:
    """Build policy terms year by year: renewals of last year's terms plus new business."""
    owners = vehicles["customer_id"].unique()
    everyone = customers["customer_id"].to_numpy()
    since = customers.set_index("customer_id")["customer_since"]
    since_year = pd.to_datetime(since).dt.year
    terms = []
    previous = pd.DataFrame()

    # Start a year early so a full book of policies is already in force on 1 January 2024
    for year in range(config.START_DATE.year - 1, config.END_DATE.year + 1):
        # Renewals: most uncancelled terms from last year renew on their end date
        if len(previous):
            keep = (previous["status"] != "cancelled") & (
                rng.random(len(previous)) < config.RENEWAL_RATE
            )
            renewing = previous[keep]
            renewals = pd.DataFrame(
                {
                    "renewal_of": renewing["policy_id"].to_numpy(),
                    "customer_id": renewing["customer_id"].to_numpy(),
                    "agent_id": renewing["agent_id"].to_numpy(),
                    "line_of_business": renewing["line_of_business"].to_numpy(),
                    "start_date": renewing["end_date"].to_numpy(),
                }
            )
            renewals = renewals[pd.to_datetime(renewals["start_date"]).dt.year == year]
        else:
            renewals = pd.DataFrame()

        # New business, avoiding customers who already hold that line this year
        n_new = (
            config.NEW_POLICIES_FIRST_YEAR
            if not len(previous)
            else config.NEW_POLICIES_LATER_YEARS
        )
        lines = weighted_choice(rng, config.LINES_OF_BUSINESS, n_new)
        new_parts = []
        for line in config.LINES_OF_BUSINESS:
            n = int((lines == line).sum())
            pool = owners if line == "motor" else everyone
            if len(renewals):
                holding = renewals.loc[
                    renewals["line_of_business"] == line, "customer_id"
                ]
                pool = np.setdiff1d(pool, holding.to_numpy())
            # Only customers who have joined by this year can buy a policy
            pool = pool[since_year.loc[pool].to_numpy() <= year]
            # New customers in the priority group buy motor cover the year they join
            must = np.array([], dtype=object)
            if line == "motor":
                joined_now = since_year.loc[pool].to_numpy() == year
                must = pool[joined_now & np.isin(pool, list(priority_ids))]
                pool = np.setdiff1d(pool, must)
            others = rng.choice(
                pool, size=min(max(n - len(must), 0), len(pool)), replace=False
            )
            chosen = np.concatenate([must, others])
            starts = random_dates(rng, year, len(chosen))
            starts = [max(d, since.loc[c]) for d, c in zip(starts, chosen)]
            new_parts.append(
                pd.DataFrame(
                    {
                        "renewal_of": None,
                        "customer_id": chosen,
                        "agent_id": rng.choice(
                            agents["agent_id"].to_numpy(), size=len(chosen)
                        ),
                        "line_of_business": line,
                        "start_date": starts,
                    }
                )
            )
        year_terms = pd.concat([renewals, *new_parts], ignore_index=True)

        # Term end and status
        year_terms["end_date"] = [add_years(d, 1) for d in year_terms["start_date"]]
        cancelled = rng.random(len(year_terms)) < config.CANCELLATION_RATE
        cancel_after = rng.integers(30, 330, len(year_terms))
        year_terms.loc[cancelled, "end_date"] = [
            d + timedelta(days=int(k))
            for d, k in zip(
                year_terms.loc[cancelled, "start_date"], cancel_after[cancelled]
            )
        ]
        year_terms["status"] = np.where(cancelled, "cancelled", "pending")
        year_terms["policy_id"] = [
            f"PO{i:07d}"
            for i in range(
                sum(map(len, terms)) + 1, sum(map(len, terms)) + len(year_terms) + 1
            )
        ]
        terms.append(year_terms)
        previous = year_terms

    policies = pd.concat(terms, ignore_index=True)

    # Status as at the end of 2026: renewed, lapsed, cancelled or still active
    renewed_ids = set(policies["renewal_of"].dropna())
    is_pending = policies["status"] == "pending"
    still_running = pd.to_datetime(policies["end_date"]) > pd.Timestamp(AS_AT)
    policies.loc[is_pending & policies["policy_id"].isin(renewed_ids), "status"] = (
        "renewed"
    )
    policies.loc[
        is_pending & ~policies["policy_id"].isin(renewed_ids) & still_running, "status"
    ] = "active"
    policies.loc[policies["status"] == "pending", "status"] = "lapsed"
    return policies


def make_properties(
    rng: np.random.Generator, policies: pd.DataFrame, customers: pd.DataFrame
) -> pd.DataFrame:
    """One insured building per customer and property line; renewals keep the same building."""
    holders = policies.loc[
        policies["line_of_business"].isin(PROPERTY_LINES),
        ["customer_id", "line_of_business"],
    ]
    holders = holders.drop_duplicates().merge(
        customers[["customer_id", "region"]], on="customer_id"
    )
    n = len(holders)

    median = (
        holders["line_of_business"]
        .map(lambda line: config.PROPERTY_VALUE[line][0])
        .to_numpy()
    )
    spread = (
        holders["line_of_business"]
        .map(lambda line: config.PROPERTY_VALUE[line][1])
        .to_numpy()
    )
    value = median * rng.lognormal(0, spread)

    return pd.DataFrame(
        {
            "property_id": [f"PR{i:06d}" for i in range(1, n + 1)],
            "customer_id": holders["customer_id"].to_numpy(),
            "property_type": holders["line_of_business"].to_numpy(),
            "region": holders["region"].to_numpy(),
            "construction": weighted_choice(rng, config.CONSTRUCTION, n),
            "flood_zone": [
                config.FLOOD_ZONE_BY_REGION.get(r, "low") for r in holders["region"]
            ],
            "sum_insured": (np.round(value / 10_000) * 10_000).astype(int),
        }
    )


def make_policies(rng, customers, vehicles, agents, priority_ids=frozenset()):
    """Return policies, policy_vehicles and properties."""
    policies = make_terms(rng, customers, vehicles, agents, priority_ids)
    properties = make_properties(rng, policies, customers)

    # Link property policies to their building
    key = properties.set_index(["customer_id", "property_type"])["property_id"]
    policies["property_id"] = [
        key.get((c, line)) if line in PROPERTY_LINES else None
        for c, line in zip(policies["customer_id"], policies["line_of_business"])
    ]

    # Motor: every vehicle the customer owns goes on the policy
    motor = policies.loc[
        policies["line_of_business"] == "motor",
        ["policy_id", "customer_id", "start_date"],
    ]
    pv = motor.merge(vehicles, on="customer_id").merge(
        customers[["customer_id", "date_of_birth", "years_licensed", "region"]],
        on="customer_id",
    )
    start = pd.to_datetime(pv["start_date"])
    pv["sum_insured"] = np.round(
        pv["vehicle_value"] * 1.0,  # values held flat: owners replace cars over time
        -3,
    )
    driver_age = (
        (start - pd.to_datetime(pv["date_of_birth"])).dt.days / 365.25
    ).astype(int)
    licensed_then = pv["years_licensed"] + (start.dt.year - config.VALUE_YEAR)
    pv["premium_share"] = motor_premium(
        pv["sum_insured"].to_numpy(),
        driver_age.to_numpy(),
        licensed_then.to_numpy(),
        pv["region"].to_numpy(),
        (pv["usage"] == "commercial").to_numpy(),
        start.to_numpy(),
    )
    policy_vehicles = pv[["policy_id", "vehicle_id", "sum_insured", "premium_share"]]

    # Annual premium: motor is the sum over vehicles; property uses its own rating
    motor_total = policy_vehicles.groupby("policy_id")["premium_share"].sum()
    prop = policies[["policy_id", "property_id", "line_of_business"]].merge(
        properties, on="property_id"
    )
    prop_premium = (
        prop["sum_insured"]
        * prop["line_of_business"].map(config.PROPERTY_RATE)
        * prop["construction"].map(config.CONSTRUCTION_FACTORS)
        * prop["flood_zone"].map(config.FLOOD_ZONE_FACTORS)
    )
    premiums = pd.concat(
        [motor_total, pd.Series(prop_premium.to_numpy(), index=prop["policy_id"])]
    )
    policies["annual_premium"] = policies["policy_id"].map(premiums).round(2)

    columns = [
        "policy_id",
        "renewal_of",
        "customer_id",
        "agent_id",
        "line_of_business",
        "property_id",
        "start_date",
        "end_date",
        "annual_premium",
        "status",
    ]
    return policies[columns], policy_vehicles.reset_index(drop=True), properties
