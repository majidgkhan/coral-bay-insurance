"""Generate Coral Bay's synthetic data and write it to data/raw/."""

from pathlib import Path

import numpy as np
from faker import Faker

from coral_bay.generator import config
from coral_bay.generator.people import make_agents, make_customers

RAW_DIR = Path("data/raw")


def main() -> None:
    rng = np.random.default_rng(config.SEED)
    Faker.seed(config.SEED)
    fake = Faker()

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    agents = make_agents(rng, fake)
    customers = make_customers(rng)

    agents.to_parquet(RAW_DIR / "agents.parquet", index=False)
    customers.to_parquet(RAW_DIR / "customers.parquet", index=False)

    print(f"agents: {len(agents):,} rows")
    print(f"customers: {len(customers):,} rows")


if __name__ == "__main__":
    main()
