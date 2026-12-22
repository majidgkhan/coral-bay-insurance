"""Build Coral Bay's DuckDB warehouse from the raw Parquet files: bronze, silver, gold, then checks.

Run with:  uv run python -m coral_bay.warehouse.build
"""

from pathlib import Path

import duckdb

RAW_DIR = Path("data/raw")
WAREHOUSE = Path("data/warehouse/coral_bay.duckdb")
SQL_DIR = Path(__file__).parent / "sql"

TABLES = [
    "agents",
    "customers",
    "vehicles",
    "policies",
    "policy_vehicles",
    "properties",
    "claims",
    "payments",
]

# Primary keys, checked for duplicates and blanks in silver and gold
KEYS = {
    "silver.agents": ["agent_id"],
    "silver.customers": ["customer_id"],
    "silver.vehicles": ["vehicle_id"],
    "silver.policies": ["policy_id"],
    "silver.policy_vehicles": ["policy_id", "vehicle_id"],
    "silver.properties": ["property_id"],
    "silver.claims": ["claim_id"],
    "silver.payments": ["payment_id"],
    "gold.dim_customer": ["customer_id"],
    "gold.dim_policy": ["policy_id"],
    "gold.fact_claims": ["claim_id"],
}

# Foreign keys: (child table, column, parent table, column)
FOREIGN_KEYS = [
    ("silver.policies", "customer_id", "silver.customers", "customer_id"),
    ("silver.policies", "agent_id", "silver.agents", "agent_id"),
    ("silver.vehicles", "customer_id", "silver.customers", "customer_id"),
    ("silver.policy_vehicles", "vehicle_id", "silver.vehicles", "vehicle_id"),
    ("silver.claims", "policy_id", "silver.policies", "policy_id"),
    ("silver.payments", "policy_id", "silver.policies", "policy_id"),
]


class QualityCheckError(Exception):
    """Raised when the warehouse fails a quality check."""


def load_bronze(con: duckdb.DuckDBPyConnection, raw_dir: Path) -> None:
    """Copy each raw file in as-is, adding when and from where it was loaded."""
    for table in TABLES:
        path = raw_dir / f"{table}.parquet"
        con.execute(
            f"""CREATE OR REPLACE TABLE bronze.{table} AS
                SELECT *, current_timestamp AS _loaded_at, '{path.name}' AS _source_file
                FROM read_parquet('{path.as_posix()}')"""
        )


def run_sql_file(con: duckdb.DuckDBPyConnection, name: str) -> None:
    con.execute((SQL_DIR / name).read_text())


def check_quality(con: duckdb.DuckDBPyConnection) -> list[str]:
    """Return a list of problems; an empty list means every check passed."""
    problems = []
    for table in [f"silver.{t}" for t in TABLES]:
        if con.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0:
            problems.append(f"{table} is empty")
    for table, cols in KEYS.items():
        key = ", ".join(cols)
        dupes = con.execute(
            f"SELECT count(*) FROM (SELECT {key} FROM {table} GROUP BY {key} HAVING count(*) > 1)"
        ).fetchone()[0]
        blanks = con.execute(
            f"SELECT count(*) FROM {table} WHERE "
            + " OR ".join(f"{c} IS NULL" for c in cols)
        ).fetchone()[0]
        if dupes:
            problems.append(f"{table}: {dupes} duplicate keys ({key})")
        if blanks:
            problems.append(f"{table}: {blanks} blank keys ({key})")
    for child, col, parent, pcol in FOREIGN_KEYS:
        orphans = con.execute(
            f"SELECT count(*) FROM {child} c WHERE c.{col} IS NOT NULL "
            f"AND NOT EXISTS (SELECT 1 FROM {parent} p WHERE p.{pcol} = c.{col})"
        ).fetchone()[0]
        if orphans:
            problems.append(
                f"{child}.{col}: {orphans} rows point to nothing in {parent}"
            )
    return problems


def build(raw_dir: Path = RAW_DIR, warehouse: Path = WAREHOUSE) -> dict[str, int]:
    """Rebuild the whole warehouse from raw files. Returns row counts for every table."""
    warehouse.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(warehouse)) as con:
        for schema in ("bronze", "silver", "gold"):
            con.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
        load_bronze(con, raw_dir)
        run_sql_file(con, "silver.sql")
        run_sql_file(con, "gold.sql")

        problems = check_quality(con)
        if problems:
            raise QualityCheckError("\n".join(problems))

        rows = con.execute(
            "SELECT table_schema || '.' || table_name FROM information_schema.tables "
            "WHERE table_type = 'BASE TABLE' ORDER BY 1"
        ).fetchall()
        return {
            name: con.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
            for (name,) in rows
        }


def main() -> None:
    counts = build()
    for name, n in counts.items():
        print(f"{name}: {n:,} rows")
    print("All quality checks passed.")


if __name__ == "__main__":
    main()
