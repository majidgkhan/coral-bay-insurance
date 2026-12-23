"""Guardrails for SQL written by an LLM.

Never trust generated SQL. Each check below stops a different way it could go wrong,
and the database connection is locked down as a second, independent layer:

    1. Exactly one statement           stops "SELECT 1; DROP TABLE ..."
    2. Read-only query (SELECT/UNION)  stops DROP, DELETE, UPDATE, COPY, ATTACH, SET, INSTALL
    3. Only gold tables                stops reading silver/bronze, where full dates of birth live
    4. No table functions              stops read_csv('/etc/passwd'), read_parquet('s3://...')
    5. Row limit                       stops pulling the whole warehouse into memory
    6. Mask sensitive output columns   customer IDs never shown in full
    +  DuckDB opened read-only with external access off: even a missed check can't
       write or read a file.
"""

import duckdb
import pandas as pd
import sqlglot
from sqlglot import exp

from coral_bay.app.queries import warehouse_path

ALLOWED_SCHEMA = "gold"
MAX_ROWS = 1000

# Columns whose values identify a person. Shown masked: CU000123 -> CU****23
SENSITIVE_COLUMNS = {"customer_id", "policy_id", "vehicle_id", "property_id", "renewal_of"}

# Statement types that only read. Anything else (Drop, Delete, Copy, Pragma, ...) is refused.
READ_ONLY_TYPES = (exp.Select, exp.Union, exp.Intersect, exp.Except)


class GuardrailError(ValueError):
    """The SQL broke a rule. The message says which one, so it can be logged and shown."""


def check_sql(sql: str) -> exp.Expression:
    """Raise GuardrailError if the SQL breaks any rule; return the parsed query if it's safe."""
    try:
        statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
    except (sqlglot.errors.ParseError, sqlglot.errors.TokenError) as error:
        raise GuardrailError(f"Could not parse the SQL: {error}") from error

    # 1. Exactly one statement
    if len(statements) != 1:
        raise GuardrailError(f"Expected one statement, got {len(statements)}")
    query = statements[0]

    # 2. Read-only: the top level and everything nested inside must be a read
    if not isinstance(query, READ_ONLY_TYPES):
        raise GuardrailError(f"Only SELECT queries are allowed, not {query.key.upper()}")
    for node in query.walk():
        if isinstance(node, (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create,
                             exp.Alter, exp.Copy, exp.Command, exp.Pragma, exp.Set)):
            raise GuardrailError(f"{node.key.upper()} is not allowed inside a query")

    # 3 and 4. Every table must be a real gold table; CTE names (WITH x AS ...) are fine
    cte_names = {cte.alias_or_name for cte in query.find_all(exp.CTE)}
    for table in query.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            raise GuardrailError(f"Table functions are not allowed: {table.this.sql('duckdb')}")
        if table.name in cte_names and not table.db:
            continue
        if table.db != ALLOWED_SCHEMA:
            where = f"{table.db}.{table.name}" if table.db else table.name
            raise GuardrailError(f"Only {ALLOWED_SCHEMA} tables are allowed, not {where}")

    return query


def with_row_limit(sql: str, max_rows: int = MAX_ROWS) -> str:
    """Wrap the query so it can never return more than max_rows rows."""
    return f"SELECT * FROM ({sql}) AS guarded LIMIT {max_rows}"


def mask_value(value: object) -> object:
    """CU000123 -> CU****23: enough to tell rows apart, not enough to identify anyone."""
    if value is None or pd.isna(value):
        return value
    text = str(value)
    if len(text) <= 4:
        return "*" * len(text)
    return text[:2] + "*" * (len(text) - 4) + text[-2:]


def mask_sensitive(df: pd.DataFrame) -> pd.DataFrame:
    """Mask every sensitive column in the result, whatever the model called it."""
    masked = df.copy()
    for column in masked.columns:
        if column.lower() in SENSITIVE_COLUMNS:
            masked[column] = masked[column].map(mask_value)
    return masked


def safe_run(sql: str) -> pd.DataFrame:
    """Check, limit, run on a locked-down connection, then mask. The only way AI SQL runs."""
    check_sql(sql)
    config = {"enable_external_access": False}  # no files, no network, no extensions
    with duckdb.connect(str(warehouse_path()), read_only=True, config=config) as con:
        df = con.execute(with_row_limit(sql)).df()
    return mask_sensitive(df)
