"""Generate Coral Bay's synthetic data and write it to data/raw/."""

from pathlib import Path

import numpy as np
from faker import Faker

from coral_bay.generator import config
from coral_bay.generator.people import make_agents, make_customers
from coral_bay.generator.policies import make_policies
from coral_bay.generator.vehicles import make_vehicles

RAW_DIR = Path("data/raw")


def main() -> None:
    rng = np.random.default_rng(config.SEED)
    Faker.seed(config.SEED)
    fake = Faker()

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    agents = make_agents(rng, fake)
    customers = make_customers(rng)
    vehicles = make_vehicles(rng, customers)
    policies, policy_vehicles, properties = make_policies(
        rng, customers, vehicles, agents
    )

    tables = {
        "agents": agents,
        "customers": customers,
        "vehicles": vehicles,
        "policies": policies,
        "policy_vehicles": policy_vehicles,
        "properties": properties,
    }
    for name, table in tables.items():
        table.to_parquet(RAW_DIR / f"{name}.parquet", index=False)
        print(f"{name}: {len(table):,} rows")


if __name__ == "__main__":
    main()
