#!/usr/bin/env python
"""
Create a DuckDB database for the STATS dataset.

This script creates a DuckDB instance with the STATS (Stack Exchange) data.

Usage:
    python -m preprocessing.create_duckdb_stats
    python -m preprocessing.create_duckdb_stats --output stats.db
    python -m preprocessing.create_duckdb_stats --data-dir /path/to/stats/csv
"""

import argparse
import os
import sys
from pathlib import Path

import duckdb


# Default paths relative to the project root
DEFAULT_DATA_DIR = "data/datasets/stats"
DEFAULT_SQL_DIR = "data/sql_scripts/duckdb"
DEFAULT_OUTPUT = "stats_duckdb.db"

# Mapping from table name to CSV filename
# Note: Table names in SQL may differ from CSV file names
TABLE_CSV_MAP = {
    "users": "users.csv",
    "posts": "posts.csv",
    "postLinks": "postLinks.csv",
    "postHistory": "postHistory.csv",
    "comments": "comments.csv",
    "votes": "votes.csv",
    "badges": "badges.csv",
    "tags": "tags.csv",
}


def get_project_root() -> Path:
    """Get the project root directory."""
    return Path(__file__).parent.parent


def create_stats_database(
    output_path: str,
    data_dir: str | None = None,
    sql_dir: str | None = None,
    verbose: bool = True,
) -> None:
    """
    Create a DuckDB database with STATS data.

    Args:
        output_path: Path for the output DuckDB database file
        data_dir: Directory containing CSV files (default: data/datasets/stats)
        sql_dir: Directory containing SQL scripts (default: data/sql_scripts/duckdb)
        verbose: Print progress messages
    """
    project_root = get_project_root()

    # Resolve paths
    if data_dir is None:
        data_dir = project_root / DEFAULT_DATA_DIR
    else:
        data_dir = Path(data_dir)

    if sql_dir is None:
        sql_dir = project_root / DEFAULT_SQL_DIR
    else:
        sql_dir = Path(sql_dir)

    create_sql_path = sql_dir / "create_queries_stats.sql"
    index_sql_path = sql_dir / "fkindexes_stats.sql"

    # Validate paths
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    if not create_sql_path.exists():
        raise FileNotFoundError(f"Create SQL file not found: {create_sql_path}")
    if not index_sql_path.exists():
        raise FileNotFoundError(f"Index SQL file not found: {index_sql_path}")

    # Remove existing database if it exists
    output_path = Path(output_path)
    if output_path.exists():
        if verbose:
            print(f"Removing existing database: {output_path}")
        output_path.unlink()

    if verbose:
        print(f"Creating DuckDB database: {output_path}")
        print(f"Data directory: {data_dir}")
        print(f"SQL scripts directory: {sql_dir}")
        print()

    # Create connection
    conn = duckdb.connect(str(output_path))

    try:
        # Step 1: Create tables
        if verbose:
            print("Step 1: Creating tables...")
        with open(create_sql_path, "r") as f:
            create_sql = f.read()
        conn.execute(create_sql)
        if verbose:
            print("  Tables created successfully")

        # Step 2: Load CSV data into tables
        if verbose:
            print("\nStep 2: Loading CSV data...")

        for table_name, csv_file in TABLE_CSV_MAP.items():
            csv_path = data_dir / csv_file
            if not csv_path.exists():
                print(f"  WARNING: CSV file not found, skipping: {csv_path}")
                continue

            if verbose:
                print(f"  Loading {table_name}...", end=" ", flush=True)

            # Use DuckDB's COPY command with CSV settings
            # STATS CSV files have headers and use default CSV formatting
            copy_sql = f"""
                COPY {table_name} FROM '{csv_path}'
                (HEADER TRUE, DELIMITER ',', QUOTE '"', ESCAPE '"', NULL '');
            """
            try:
                conn.execute(copy_sql)
                # Get row count
                result = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()
                row_count = result[0] if result else 0
                if verbose:
                    print(f"{row_count:,} rows")
            except Exception as e:
                print(f"ERROR: {e}")
                raise

        # Step 3: Create indexes
        if verbose:
            print("\nStep 3: Creating indexes...")
        with open(index_sql_path, "r") as f:
            index_sql = f.read()

        # Execute each index statement separately
        for statement in index_sql.strip().split(";"):
            statement = statement.strip()
            if statement:
                try:
                    conn.execute(statement)
                    if verbose:
                        # Extract index name from statement
                        parts = statement.lower().split()
                        idx_name = parts[2] if len(parts) > 2 else "unknown"
                        print(f"  Created index: {idx_name}")
                except Exception as e:
                    print(f"  WARNING: Failed to create index: {e}")

        if verbose:
            print("\nDatabase creation completed successfully!")
            print(f"Output: {output_path}")

            # Print summary
            print("\nTable summary:")
            for table_name in TABLE_CSV_MAP.keys():
                try:
                    result = conn.execute(
                        f"SELECT COUNT(*) FROM {table_name}"
                    ).fetchone()
                    row_count = result[0] if result else 0
                    print(f"  {table_name}: {row_count:,} rows")
                except Exception:
                    print(f"  {table_name}: (table not found)")

    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(
        description="Create a DuckDB database for the STATS dataset."
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=DEFAULT_OUTPUT,
        help=f"Output database file path (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help=f"Directory containing CSV files (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--sql-dir",
        type=str,
        default=None,
        help=f"Directory containing SQL scripts (default: {DEFAULT_SQL_DIR})",
    )
    parser.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        help="Suppress progress messages",
    )

    args = parser.parse_args()

    try:
        create_stats_database(
            output_path=args.output,
            data_dir=args.data_dir,
            sql_dir=args.sql_dir,
            verbose=not args.quiet,
        )
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
