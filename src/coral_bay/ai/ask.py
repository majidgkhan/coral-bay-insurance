"""Ask the data: a plain-English question becomes one SQL query on the gold layer.

Flow: question -> prompt (schema + metric definitions) -> LLM -> SQL -> check -> DuckDB -> table.

Run it:
    uv run python -m coral_bay.ai.ask "What was the motor loss ratio by year?"
    uv run python -m coral_bay.ai.ask "..." --provider gemini
    uv run python -m coral_bay.ai.ask "..." --all      # every provider with a key, side by side
"""

import argparse
import re
import time
from pathlib import Path

import duckdb
import pandas as pd

from coral_bay.ai.guardrails import safe_run
from coral_bay.ai.llm import available_providers, complete, model_for
from coral_bay.app.queries import run

METRICS_FILE = Path("docs/metrics.yaml")

SYSTEM_PROMPT = """You write DuckDB SQL for Coral Bay Insurance, a fictional Caribbean insurer.

Rules:
- Reply with exactly one SELECT statement (a WITH ... SELECT is fine). No explanation, no markdown.
- Use only the gold tables and views listed below, always written with the gold. prefix.
- When the question involves a metric defined below, use its formula and follow its notes exactly.
- When filtering a text column, use one of its listed values exactly as written (case matters).
- Round money to 2 decimals and ratios to 4.
- Results are capped at 1000 rows, so aggregate rather than listing raw records.

Gold tables and columns:
{schema}

Metric definitions:
{metrics}
"""


MAX_LISTED_VALUES = 15  # list a text column's values only if it has this many or fewer


def category_values(table: str, column: str) -> list[str] | None:
    """The distinct values of a low-cardinality text column, e.g. line_of_business.

    Without these the model guesses spellings ('Motor' vs 'motor') and a WHERE
    filter silently returns nothing. IDs and names have too many values to list.
    """
    df = run(
        f'SELECT DISTINCT "{column}" AS v FROM gold."{table}" '
        f'WHERE "{column}" IS NOT NULL ORDER BY 1 LIMIT {MAX_LISTED_VALUES + 1}'
    )
    values = [str(v) for v in df["v"]]
    return values if len(values) <= MAX_LISTED_VALUES else None


def gold_schema() -> str:
    """Every gold table and view with its columns, read live from the warehouse,
    plus the exact values of each categorical text column."""
    cols = run(
        """SELECT table_name, column_name, data_type
           FROM information_schema.columns
           WHERE table_schema = 'gold'
           ORDER BY table_name, ordinal_position"""
    )
    lines = []
    for table, group in cols.groupby("table_name", sort=True):
        parts = []
        for column, dtype in zip(group["column_name"], group["data_type"]):
            part = f"{column} {dtype}"
            if dtype == "VARCHAR" and (values := category_values(table, column)):
                part += " [values: " + ", ".join(f"'{v}'" for v in values) + "]"
            parts.append(part)
        lines.append(f"gold.{table}({', '.join(parts)})")
    return "\n".join(lines)


def build_system_prompt() -> str:
    return SYSTEM_PROMPT.format(schema=gold_schema(), metrics=METRICS_FILE.read_text())


def extract_sql(reply: str) -> str:
    """Pull the SQL out of the reply, even if the model wrapped it in ```sql fences."""
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", reply, re.DOTALL | re.IGNORECASE)
    sql = fenced.group(1) if fenced else reply
    return sql.strip().rstrip(";").strip()


def ask(question: str, provider: str | None = None) -> tuple[str, pd.DataFrame]:
    """Return the SQL the LLM wrote and the rows it produced.

    The SQL only ever runs through safe_run: checked, row-limited, run on a
    locked-down connection and masked. A broken rule raises GuardrailError.
    If the database rejects the SQL, the model gets one retry with the error.
    """
    system = build_system_prompt()
    sql = extract_sql(complete(system, question, provider))
    try:
        return sql, safe_run(sql)
    except duckdb.Error as error:
        # The database rejected the SQL (a misspelt table or column, a type mistake).
        # Give the model one chance to fix it, showing it the exact error.
        # Guardrail refusals are NOT retried: the model shouldn't get to probe the rules.
        retry = (
            f"{question}\n\nYour previous SQL:\n{sql}\n\nfailed with this error:\n"
            f"{str(error).splitlines()[0]}\n\nReply with corrected SQL only."
        )
        sql = extract_sql(complete(system, retry, provider))
        return sql, safe_run(sql)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask Coral Bay's data a question.")
    parser.add_argument("question")
    parser.add_argument("--provider", help="groq, gemini, openrouter or github")
    parser.add_argument("--all", action="store_true", help="try every provider with a key")
    args = parser.parse_args()

    providers = available_providers() if args.all else [args.provider]
    if args.all and not providers:
        raise SystemExit("No API keys found in .env")

    for provider in providers:
        label = provider or "default"
        print(f"\n=== {label} ({model_for(provider) if provider else ''}) ===")
        start = time.perf_counter()
        try:
            sql, df = ask(args.question, provider)
            print(sql, "\n")
            print(df.to_string(index=False, max_rows=20))
        except Exception as error:  # show the failure and move on to the next provider
            print(f"FAILED: {type(error).__name__}: {error}")
        print(f"({time.perf_counter() - start:.1f} s)")


if __name__ == "__main__":
    main()
