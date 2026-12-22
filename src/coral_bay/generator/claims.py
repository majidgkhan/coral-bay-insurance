"""Generate Coral Bay's claims: normal claims, the planted story, and two decoys."""

import numpy as np
import pandas as pd

from coral_bay.generator import config

AS_AT = pd.Timestamp(config.END_DATE)


def earned_window(start: pd.Series, end: pd.Series) -> tuple[pd.Series, np.ndarray]:
    """End of cover up to the cut-off date, and the years of cover earned."""
    stop = pd.concat(
        [pd.to_datetime(end), pd.Series(AS_AT, index=end.index)], axis=1
    ).min(axis=1)
    years = np.clip((stop - pd.to_datetime(start)).dt.days.to_numpy(), 0, None) / 365.25
    return stop, years


def random_days_between(rng, start: pd.Series, stop: pd.Series) -> pd.Series:
    """A random date between each start and stop."""
    span = (stop - pd.to_datetime(start)).dt.days.clip(lower=1).to_numpy()
    return pd.to_datetime(start) + pd.to_timedelta(
        (rng.random(len(span)) * span).astype(int), unit="D"
    )


def claim_sizes(
    rng, mean: np.ndarray, line: str, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Pick a cause for each claim and a size around the mean for that cause."""
    causes = config.CLAIM_CAUSES[line]
    names = list(causes)
    shares = np.array([causes[c][0] for c in names], dtype=float)
    relative = np.array([causes[c][1] for c in names])
    relative = (
        relative / (shares / shares.sum() * relative).sum()
    )  # keep the overall mean unchanged
    pick = rng.choice(len(names), size=n, p=shares / shares.sum())
    sigma = config.SEVERITY_SPREAD
    size = mean * relative[pick] * rng.lognormal(-(sigma**2) / 2, sigma, n)
    return np.array(names, dtype=object)[pick], size


def in_segment(driver_age, sum_insured, region) -> np.ndarray:
    """Drivers under 25 with vehicles over TT$250k in the three segment regions."""
    return (
        (np.asarray(driver_age) < config.SEGMENT_MAX_AGE)
        & (np.asarray(sum_insured) > config.SEGMENT_MIN_VALUE)
        & np.isin(np.asarray(region), config.SEGMENT_REGIONS)
    )


def motor_claims(rng, policies, policy_vehicles, customers) -> pd.DataFrame:
    """Accident, theft and windscreen claims for each insured vehicle."""
    pv = policy_vehicles.merge(
        policies[["policy_id", "customer_id", "start_date", "end_date"]], on="policy_id"
    ).merge(customers[["customer_id", "date_of_birth", "region"]], on="customer_id")
    start = pd.to_datetime(pv["start_date"])
    stop, years = earned_window(pv["start_date"], pv["end_date"])

    driver_age = (
        (start - pd.to_datetime(pv["date_of_birth"])).dt.days / 365.25
    ).astype(int)
    risky = in_segment(driver_age, pv["sum_insured"], pv["region"])

    # Expected cost is set against the price before the rate cut, so the cut makes the book cheaper but not safer
    cut = np.where(
        start >= pd.Timestamp(config.RATE_CUT_DATE), config.MOTOR_RATE_CUT, 1.0
    )
    full_price = pv["premium_share"].to_numpy() / cut
    cost_per_year = (
        full_price
        * config.TARGET_LOSS_RATIO["motor"]
        * np.where(risky, config.SEGMENT_RISK_MULTIPLIER, 1.0)
    )
    frequency = config.CLAIM_FREQUENCY["motor"] * np.where(
        risky, config.SEGMENT_FREQUENCY_MULTIPLIER, 1.0
    )

    counts = rng.poisson(frequency * years)
    rows = pv.loc[pv.index.repeat(counts)].reset_index(drop=True)
    mean = np.repeat(cost_per_year / frequency, counts)
    cause, size = claim_sizes(rng, mean, "motor", len(rows))
    return pd.DataFrame(
        {
            "policy_id": rows["policy_id"],
            "vehicle_id": rows["vehicle_id"],
            "loss_date": random_days_between(
                rng, rows["start_date"], stop.repeat(counts).reset_index(drop=True)
            ),
            "cause": cause,
            "amount_claimed": np.minimum(size, rows["sum_insured"].to_numpy()),
        }
    )


def property_claims(rng, policies, properties) -> pd.DataFrame:
    """Fire, storm and burglary claims for home and commercial property."""
    parts = []
    prop = policies.merge(properties[["property_id", "sum_insured"]], on="property_id")
    for line, group in prop.groupby("line_of_business"):
        group = group.reset_index(drop=True)
        stop, years = earned_window(group["start_date"], group["end_date"])
        frequency = config.CLAIM_FREQUENCY[line]
        counts = rng.poisson(frequency * years)
        rows = group.loc[group.index.repeat(counts)].reset_index(drop=True)
        mean = np.repeat(
            group["annual_premium"].to_numpy()
            * config.TARGET_LOSS_RATIO[line]
            / frequency,
            counts,
        )
        cause, size = claim_sizes(rng, mean, line, len(rows))
        parts.append(
            pd.DataFrame(
                {
                    "policy_id": rows["policy_id"],
                    "vehicle_id": None,
                    "loss_date": random_days_between(
                        rng,
                        rows["start_date"],
                        stop.repeat(counts).reset_index(drop=True),
                    ),
                    "cause": cause,
                    "amount_claimed": np.minimum(size, rows["sum_insured"].to_numpy()),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def flood_claims(rng, policies, policy_vehicles, properties, customers) -> pd.DataFrame:
    """Decoy 1: floods every June to November, across all lines, worst in flood zones."""
    first_vehicle = policy_vehicles.drop_duplicates("policy_id")[
        ["policy_id", "vehicle_id", "sum_insured"]
    ]
    terms = policies.merge(customers[["customer_id", "region"]], on="customer_id")
    terms = terms.merge(first_vehicle, on="policy_id", how="left")
    terms = terms.merge(
        properties[["property_id", "flood_zone", "sum_insured"]],
        on="property_id",
        how="left",
        suffixes=("", "_property"),
    )
    terms["sum_insured"] = terms["sum_insured"].fillna(terms["sum_insured_property"])
    region_zone = terms["region"].map(
        lambda r: config.FLOOD_ZONE_BY_REGION.get(r, "low")
    )
    terms["flood_zone"] = terms["flood_zone"].fillna(region_zone)

    start = pd.to_datetime(terms["start_date"])
    stop, _ = earned_window(terms["start_date"], terms["end_date"])
    parts = []
    for year in range(config.START_DATE.year, config.END_DATE.year + 1):
        season_start = pd.Timestamp(year, min(config.FLOOD_MONTHS), 1)
        season_end = pd.Timestamp(year, max(config.FLOOD_MONTHS) + 1, 1)
        lo = start.where(start > season_start, season_start)
        hi = stop.where(stop < season_end, season_end)
        years = np.clip((hi - lo).dt.days.to_numpy(), 0, None) / 365.25
        rate = (
            terms["flood_zone"].map(config.FLOOD_FREQUENCY).to_numpy() * 2
        )  # season is half the year
        counts = rng.poisson(rate * years)
        rows = terms.loc[terms.index.repeat(counts)].reset_index(drop=True)
        size = (
            rows["line_of_business"].map(config.FLOOD_SEVERITY).to_numpy()
            * rows["sum_insured"].to_numpy()
        )
        parts.append(
            pd.DataFrame(
                {
                    "policy_id": rows["policy_id"],
                    "vehicle_id": rows["vehicle_id"],
                    "loss_date": random_days_between(
                        rng,
                        lo.repeat(counts).reset_index(drop=True),
                        hi.repeat(counts).reset_index(drop=True),
                    ),
                    "cause": "flood",
                    "amount_claimed": size * rng.lognormal(-0.18, 0.6, len(rows)),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def fraud_claims(rng, policies, policy_vehicles) -> pd.DataFrame:
    """Decoy 2: staged claims through two agents, soon after the policy starts, at round amounts."""
    motor = policies[
        (policies["agent_id"].isin(config.FRAUD_AGENTS))
        & (policies["line_of_business"] == "motor")
    ]
    motor = motor[pd.to_datetime(motor["start_date"]) < AS_AT - pd.Timedelta(days=45)]
    staged = motor[rng.random(len(motor)) < config.FRAUD_RATE]
    staged = staged.merge(
        policy_vehicles.drop_duplicates("policy_id")[["policy_id", "vehicle_id"]],
        on="policy_id",
    )
    return pd.DataFrame(
        {
            "policy_id": staged["policy_id"].to_numpy(),
            "vehicle_id": staged["vehicle_id"].to_numpy(),
            "loss_date": pd.to_datetime(staged["start_date"]).to_numpy()
            + pd.to_timedelta(rng.integers(3, 40, len(staged)), unit="D").to_numpy(),
            "cause": "collision",
            "amount_claimed": rng.choice(config.FRAUD_AMOUNTS, len(staged)).astype(
                float
            ),
            "fast_report": True,
        }
    )


def make_claims(rng, policies, policy_vehicles, properties, customers) -> pd.DataFrame:
    """All claims reported by the cut-off date, with status and amount paid."""
    claims = pd.concat(
        [
            motor_claims(rng, policies, policy_vehicles, customers),
            property_claims(rng, policies, properties),
            flood_claims(rng, policies, policy_vehicles, properties, customers),
            fraud_claims(rng, policies, policy_vehicles),
        ],
        ignore_index=True,
    )
    fast = (
        claims.get("fast_report", pd.Series(False, index=claims.index))
        .fillna(False)
        .astype(bool)
        .to_numpy()
    )
    delay = np.where(
        fast,
        rng.integers(0, 3, len(claims)),
        rng.exponential(10, len(claims)).astype(int),
    )
    claims["loss_date"] = pd.to_datetime(claims["loss_date"])
    claims["report_date"] = claims["loss_date"] + pd.to_timedelta(delay, unit="D")
    in_window = claims["loss_date"] >= pd.Timestamp(config.START_DATE)
    claims = claims[
        in_window & (claims["loss_date"] <= AS_AT) & (claims["report_date"] <= AS_AT)
    ]
    claims = claims.sort_values(["report_date", "policy_id"]).reset_index(drop=True)

    n = len(claims)
    claimed = np.round(
        claims["amount_claimed"].to_numpy(), 2
    )  # staged claims are already round
    is_open = claims["report_date"] > AS_AT - pd.Timedelta(days=config.OPEN_WITHIN_DAYS)
    declined = ~is_open & (rng.random(n) < config.DECLINE_RATE)
    status = np.select([is_open, declined], ["open", "declined"], "paid")
    paid = np.where(
        status == "paid",
        np.round(claimed * rng.uniform(0.85, 1.0, n), 2),
        np.where(status == "declined", 0.0, np.nan),
    )

    return pd.DataFrame(
        {
            "claim_id": [f"CL{i:07d}" for i in range(1, n + 1)],
            "policy_id": claims["policy_id"].to_numpy(),
            "vehicle_id": claims["vehicle_id"].to_numpy(),
            "loss_date": claims["loss_date"].dt.date.to_numpy(),
            "report_date": claims["report_date"].dt.date.to_numpy(),
            "cause": claims["cause"].to_numpy(),
            "amount_claimed": claimed,
            "amount_paid": paid,
            "status": status,
        }
    )
