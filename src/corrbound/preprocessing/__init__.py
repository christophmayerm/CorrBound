"""
Preprocessing module for degree vector building.

This module provides tools for building degree vectors from database statistics
for cardinality estimation. It supports both STATS and JOBLight datasets.

Example:
    from preprocessing import DegreeVectorBuilder

    with DegreeVectorBuilder(
        dataset="stats",
        db_path="stats.db",
        mcv_path="data/mcv_stats"
    ) as builder:
        vectors = builder.build_vectors()
        reduced, weights, matrices = builder.tensor_decomp_greedy(vectors, R=15000)
        optimized = builder.optimize_storage(reduced)
        builder.save(optimized, "output.pkl")
"""

from .degree_vector_builder import DegreeVectorBuilder
from .config import DatasetConfig, get_config, get_stats_config, get_joblight_config

__all__ = [
    "DegreeVectorBuilder",
    "DatasetConfig",
    "get_config",
    "get_stats_config",
    "get_joblight_config",
]
