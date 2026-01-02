#!/usr/bin/env python
"""
Test script to run the preprocessing pipeline for STATS and/or JOBLight datasets.

Usage:
    # K-way mode (default)
    python -m preprocessing.run_preprocessing --dataset stats
    python -m preprocessing.run_preprocessing --dataset joblight
    python -m preprocessing.run_preprocessing --dataset both
    python -m preprocessing.run_preprocessing --dataset stats --R 25000  # custom R

    # Two-way mode
    python -m preprocessing.run_preprocessing --mode two-way --dataset stats
    python -m preprocessing.run_preprocessing --mode two-way --dataset both
"""

import argparse
import time
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing import DegreeVectorBuilder

# Dataset-specific default R values (for k-way mode)
DEFAULT_R_STATS = 15000
DEFAULT_R_JOBLIGHT = 250000


def run_stats_k_way(R: int, output_dir: str = "."):
    """Run k-way preprocessing for STATS dataset."""
    print("=" * 60)
    print("STATS Dataset Preprocessing (K-Way)")
    print("=" * 60)

    db_path = "stats_db.db"
    mcv_path = "data/mcv_stats"

    if not os.path.exists(db_path):
        print(f"ERROR: Database not found at {db_path}")
        print("Please ensure stats_db.db exists in the current directory.")
        return None

    if not os.path.exists(mcv_path):
        print(f"ERROR: MCV directory not found at {mcv_path}")
        return None

    output_path = os.path.join(output_dir, f"dict_vectors_k_way_join_stats_{R}.pkl")

    start_time = time.time()

    with DegreeVectorBuilder(
        dataset="stats",
        db_path=db_path,
        mcv_path=mcv_path
    ) as builder:
        result = builder.run_pipeline(R=R, output_path=output_path)

    end_time = time.time()
    print(f"\nSTATS k-way preprocessing completed in {end_time - start_time:.2f} seconds")
    print(f"Output saved to: {output_path}")

    return result


def run_joblight_k_way(R: int, output_dir: str = "."):
    """Run k-way preprocessing for JOBLight dataset."""
    print("=" * 60)
    print("JOBLight Dataset Preprocessing (K-Way)")
    print("=" * 60)

    db_path = "job_duckdb.db"
    mcv_path = "data/mcv_joblight"

    if not os.path.exists(db_path):
        print(f"ERROR: Database not found at {db_path}")
        print("Please ensure job_duckdb.db exists in the current directory.")
        return None

    if not os.path.exists(mcv_path):
        print(f"ERROR: MCV directory not found at {mcv_path}")
        return None

    output_path = os.path.join(output_dir, f"dict_vectors_k_way_join_joblight_{R}.pkl")

    start_time = time.time()

    with DegreeVectorBuilder(
        dataset="joblight",
        db_path=db_path,
        mcv_path=mcv_path
    ) as builder:
        result = builder.run_pipeline(R=R, output_path=output_path)

    end_time = time.time()
    print(f"\nJOBLight k-way preprocessing completed in {end_time - start_time:.2f} seconds")
    print(f"Output saved to: {output_path}")

    return result


def run_stats_two_way(output_dir: str = "."):
    """Run two-way preprocessing for STATS dataset."""
    print("=" * 60)
    print("STATS Dataset Preprocessing (Two-Way)")
    print("=" * 60)

    db_path = "stats_db.db"
    mcv_path = "data/mcv_stats"

    if not os.path.exists(db_path):
        print(f"ERROR: Database not found at {db_path}")
        print("Please ensure stats_db.db exists in the current directory.")
        return None

    if not os.path.exists(mcv_path):
        print(f"ERROR: MCV directory not found at {mcv_path}")
        return None

    output_path = os.path.join(output_dir, "dict_vectors_two_way_join_stats.pkl")

    start_time = time.time()

    with DegreeVectorBuilder(
        dataset="stats",
        db_path=db_path,
        mcv_path=mcv_path
    ) as builder:
        # Uses default SVD k values from config
        result = builder.run_pipeline_two_way(output_path=output_path)

    end_time = time.time()
    print(f"\nSTATS two-way preprocessing completed in {end_time - start_time:.2f} seconds")
    print(f"Output saved to: {output_path}")

    return result


def run_joblight_two_way(output_dir: str = "."):
    """Run two-way preprocessing for JOBLight dataset."""
    print("=" * 60)
    print("JOBLight Dataset Preprocessing (Two-Way)")
    print("=" * 60)

    db_path = "job_duckdb.db"
    mcv_path = "data/mcv_joblight"

    if not os.path.exists(db_path):
        print(f"ERROR: Database not found at {db_path}")
        print("Please ensure job_duckdb.db exists in the current directory.")
        return None

    if not os.path.exists(mcv_path):
        print(f"ERROR: MCV directory not found at {mcv_path}")
        return None

    output_path = os.path.join(output_dir, "dict_vectors_two_way_join_joblight.pkl")

    start_time = time.time()

    with DegreeVectorBuilder(
        dataset="joblight",
        db_path=db_path,
        mcv_path=mcv_path
    ) as builder:
        # Uses default SVD k values from config
        result = builder.run_pipeline_two_way(output_path=output_path)

    end_time = time.time()
    print(f"\nJOBLight two-way preprocessing completed in {end_time - start_time:.2f} seconds")
    print(f"Output saved to: {output_path}")

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Run preprocessing pipeline for degree vector building."
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["k-way", "two-way"],
        default="k-way",
        help="Preprocessing mode: k-way (tensor decomposition) or two-way (SVD)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["stats", "joblight", "both"],
        default="stats",
        help="Dataset to process (default: stats)"
    )
    parser.add_argument(
        "--R",
        type=int,
        default=None,
        help=f"[k-way only] Number of columns to keep (default: {DEFAULT_R_STATS} for stats, {DEFAULT_R_JOBLIGHT} for joblight)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=".",
        help="Output directory for pickle files (default: current directory)"
    )

    args = parser.parse_args()

    # Determine R values (use dataset-specific defaults if not specified)
    R_stats = args.R if args.R is not None else DEFAULT_R_STATS
    R_joblight = args.R if args.R is not None else DEFAULT_R_JOBLIGHT

    print(f"Configuration:")
    print(f"  Mode: {args.mode}")
    print(f"  Dataset: {args.dataset}")
    if args.mode == "k-way":
        if args.dataset == "stats":
            print(f"  R (dimensionality): {R_stats}")
        elif args.dataset == "joblight":
            print(f"  R (dimensionality): {R_joblight}")
        else:  # both
            print(f"  R (dimensionality): stats={R_stats}, joblight={R_joblight}")
    else:  # two-way
        print("  SVD k values: using dataset defaults")
    print(f"  Output directory: {args.output_dir}")
    print()

    # Create output directory if it doesn't exist
    if args.output_dir != "." and not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    if args.mode == "k-way":
        if args.dataset in ["stats", "both"]:
            run_stats_k_way(R_stats, args.output_dir)
            print()

        if args.dataset in ["joblight", "both"]:
            run_joblight_k_way(R_joblight, args.output_dir)

    else:  # two-way
        if args.dataset in ["stats", "both"]:
            run_stats_two_way(args.output_dir)
            print()

        if args.dataset in ["joblight", "both"]:
            run_joblight_two_way(args.output_dir)

    print("\nDone!")


if __name__ == "__main__":
    main()
