# pyright: basic, reportReturnType=false


import time
from typing import Any
from tqdm import tqdm
from collections import defaultdict

from duckdb import DuckDBPyConnection

from corrbound.acyclic.stat_generator.sql_utils import SqlCommand


def execute_with_timing(commands: list[SqlCommand], con: DuckDBPyConnection) -> dict[str, float]:
    """
    Execute each command in 'commands', measure how long each takes.
    Returns dict { tag -> total_time_in_seconds }.
    """
    times_per_tag: defaultdict[str, float] = defaultdict(float)

    with tqdm(total=len(commands), desc="Executing queries") as pbar:
        for cmd in commands:
            sql_text: str = cmd["sql"]
            tag: str = cmd["tag"]
            # print(sql_text)

            pbar.set_postfix_str(f"Current: {tag}")

            start = time.perf_counter()

            con.execute(sql_text)

            end = time.perf_counter()

            times_per_tag[tag] += end - start
            pbar.update(1)

    return times_per_tag


def write_commands_to_file(commands: list[SqlCommand], output_file: str) -> None:
    """
    Write the commands to a file as raw SQL (plus comments).
    """
    with open(output_file, "w") as f_out:
        for cmd in commands:
            f_out.write(cmd["sql"] + "\n\n")
    print(f"[INFO] Wrote {len(commands)} commands to {output_file}")


def execute_fetchone_sql(con: DuckDBPyConnection, sql: str) -> list[Any]:
    """Execute SQL and return the result."""
    return con.execute(sql).fetchone()


def table_exists(con: DuckDBPyConnection, table_name: str) -> bool:
    """Check if a table exists in the database."""
    res: tuple[int] | None = con.execute(
        f"SELECT COUNT(*) FROM information_schema.tables WHERE table_name = '{table_name}'"
    ).fetchone()
    if res is None:
        return False
    return res[0] > 0


def select_timestamp(attribute: str, attr_type: str) -> str:
    if attr_type == "date" or attr_type == "DATETIME":
        return f"CAST(epoch({attribute}) AS INT)"
    return attribute
