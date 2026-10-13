"""
Dataset configuration for degree vector building.
Supports STATS and JOBLight datasets.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple, Any
import sys
import os

# Add parent directory to path to import db modules
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@dataclass
class DatasetConfig:
    """Configuration for a dataset."""
    name: str
    join_variables: Dict[str, Dict[str, List[str]]]
    domain_sizes_join_variables: Dict[str, Tuple[int, int, int]]
    shift_domain_variables: Dict[str, int]
    join_var_relation_to_data_var: Dict[Tuple[str, str], str]
    map_rel_join_col_to_join_var: Dict[Tuple[str, str], str]
    file_prefix: str
    case_sensitive_filenames: bool
    svd_k_values: Dict[str, int]  # SVD k values per join variable (for two-way)


def get_stats_config() -> DatasetConfig:
    """Get configuration for the STATS dataset."""
    from corrbound.tensor import db_stats as db

    return DatasetConfig(
        name="stats",
        join_variables=db.join_variables,
        domain_sizes_join_variables=db.domain_sizes_join_variables,
        shift_domain_variables=db.shift_domain_variables,
        join_var_relation_to_data_var=db.join_var_relation_to_data_var,
        map_rel_join_col_to_join_var=db.map_rel_join_col_to_join_var,
        file_prefix="stats_",
        case_sensitive_filenames=False,
        svd_k_values={"users_id": 1000, "posts_id": 1500},
    )


def get_joblight_config() -> DatasetConfig:
    """Get configuration for the JOBLight dataset."""
    from corrbound.tensor import db_joblight as db

    return DatasetConfig(
        name="joblight",
        join_variables=db.join_variables,
        domain_sizes_join_variables=db.domain_sizes_join_variables,
        shift_domain_variables=db.shift_domain_variables,
        join_var_relation_to_data_var=db.join_var_relation_to_data_var,
        map_rel_join_col_to_join_var=db.map_rel_join_col_to_join_var,
        file_prefix="joblight_",
        case_sensitive_filenames=True,
        svd_k_values={"movie_id": 1000},
    )


def get_config(dataset: str) -> DatasetConfig:
    """
    Get configuration for a dataset by name.

    Args:
        dataset: Dataset name ("stats" or "joblight")

    Returns:
        DatasetConfig for the specified dataset

    Raises:
        ValueError: If dataset name is not recognized
    """
    configs = {
        "stats": get_stats_config,
        "joblight": get_joblight_config,
    }

    if dataset.lower() not in configs:
        raise ValueError(f"Unknown dataset: {dataset}. Available: {list(configs.keys())}")

    return configs[dataset.lower()]()
