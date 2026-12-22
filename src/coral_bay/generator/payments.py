"""Generate premium payments for each policy term."""

import numpy as np
import pandas as pd

from coral_bay.generator import config
from coral_bay.generator.people import weighted_choice

AS_AT = pd.Timestamp(config.END_DATE)


def make_payments(rng: np.random.Generator, policies: pd.DataFrame) -> pd.DataFrame:
    """Annual plans pay once at the start; monthly plans pay each month while cover runs."""
    terms = policies[
        ["policy_id", "start_date", "end_date", "annual_premium"]
    ].reset_index(drop=True)
    plan = weighted_choice(rng, config.PAYMENT_PLANS, len(terms))
    method = weighted_choice(
        rng, config.PAYMENT_METHODS, len(terms)
    )  # a customer keeps one method per term
    instalments = np.where(plan == "monthly", 12, 1)

    rows = terms.loc[terms.index.repeat(instalments)].reset_index(drop=True)
    number = rows.groupby("policy_id").cumcount().to_numpy()
    rows["due"] = pd.to_datetime(rows["start_date"]) + pd.to_timedelta(
        number * 30.4375, unit="D"
    ).round("D")
    rows["amount"] = rows["annual_premium"] / np.repeat(instalments, instalments)
    rows["method"] = np.repeat(method, instalments)

    # Stop when cover ends (for example a cancellation) or at the cut-off date
    late = rng.random(len(rows)) < config.LATE_PAYMENT_RATE
    delay = np.where(
        late, rng.integers(10, 46, len(rows)), rng.integers(-5, 3, len(rows))
    )
    rows["payment_date"] = rows["due"] + pd.to_timedelta(delay, unit="D")
    in_window = rows["payment_date"].between(pd.Timestamp(config.START_DATE), AS_AT)
    rows = rows[(rows["due"] < pd.to_datetime(rows["end_date"])) & in_window]
    rows = rows.sort_values(["payment_date", "policy_id"]).reset_index(drop=True)

    return pd.DataFrame(
        {
            "payment_id": [f"PA{i:07d}" for i in range(1, len(rows) + 1)],
            "policy_id": rows["policy_id"],
            "payment_date": rows["payment_date"].dt.date,
            "amount": rows["amount"].round(2),
            "method": rows["method"],
        }
    )
