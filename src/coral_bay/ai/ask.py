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

import pandas as pd

from coral_bay.ai.llm import available_providers, complete, model_for
from coral_bay.app.queries import run

METRICS_FILE = Path("docs/metrics.yaml")

SYSTEM_PROMPT = """You write DuckDB SQL for Coral Bay Insurance, a fictional Caribbean insurer.

Rules:
- Reply with exactly one SELECT statement (a WITH ... SELECT is fine). No explanation, no markdown.
- Use only the gold tables and views listed below, always written with the gold. prefix.
- When the question involves a metric defined below, use its formula and follow its notes exactly.
- Round money to 2 decimals and ratios to 4.
- Add LIMIT 1000 unless the result is already aggregated to a few rows.

Gold tables and columns:
{schema}

Metric definitions:
{metrics}
"""


def gold_schema() -> str:
    """Every gold table and view with its columns, read live from the warehouse."""
    df = run(
        """SELECT table_name,
                  string_agg(column_name || ' ' || data_type, ', ' ORDER BY ordinal_position) AS cols
           FROM information_schema.columns
           WHERE table_schema = 'gold'
           GROUP BY table_name
           ORDER BY table_name"""
    )
    return "\n".join(f"gold.{t}({c})" for t, c in zip(df["table_name"], df["cols"]))


def build_system_prompt() -> str:
    return SYSTEM_PROMPT.format(schema=gold_schema(), metrics=METRICS_FILE.read_text())


def extract_sql(reply: str) -> str:
    """Pull the SQL out of the reply, even if the model wrapped it in ```sql fences."""
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", reply, re.DOTALL | re.IGNORECASE)
    sql = fenced.group(1) if fenced else reply
    return sql.strip().rstrip(";").strip()


def looks_like_select(sql: str) -> bool:
    """First, simple check. Proper guardrails with tests are the next subtask."""
    return re.match(r"^\s*(select|with)\b", sql, re.IGNORECASE) is not None and ";" not in sql


def ask(question: str, provider: str | None = None) -> tuple[str, pd.DataFrame]:
    """Return the SQL the LLM wrote and the rows it produced."""
    reply = complete(build_system_prompt(), question, provider)
    sql = extract_sql(reply)
    if not looks_like_select(sql):
        raise ValueError(f"Refused: not a single SELECT statement:\n{sql}")
    # run() opens the warehouse read-only, so even a missed write would fail here
    return sql, run(sql)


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
