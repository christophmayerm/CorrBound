# Preprocessing Module

> **Not used by the reproduction scripts.** The paper pickles are built by
> `scripts/build_tensors.py`, which wraps `corrbound.tensor.data_preparation` (k-way) and
> `corrbound.tensor.data_preparation_svd` (2-way), i.e. the code the paper script
> `benchmarks/experiments/accuracy_acyclic_tensor.py` called. This `DegreeVectorBuilder` is a later
> refactoring that does not run with the shipped `corrbound.tensor.db_stats` / `db_joblight`
> modules (it passes `largest_bucket=` to `get_degree_vector_relation_histogram_bucket`, which
> they do not accept) and uses cwd-relative default paths.

## Prerequisites
- `stats_db.db` or `job_duckdb.db` in working directory
- `data/mcv_stats/` or `data/mcv_joblight/` with CSV files

## Usage

```bash
source venv/bin/activate

# K-way mode (tensor decomposition)
python -m preprocessing.run_preprocessing --mode k-way --dataset stats      # R=15000
python -m preprocessing.run_preprocessing --mode k-way --dataset joblight   # R=250000

# Two-way mode (SVD)
python -m preprocessing.run_preprocessing --mode two-way --dataset stats    # k=1000/1500
python -m preprocessing.run_preprocessing --mode two-way --dataset joblight # k=1000

# Both datasets
python -m preprocessing.run_preprocessing --mode k-way --dataset both
python -m preprocessing.run_preprocessing --mode two-way --dataset both

# Custom R value (k-way only)
python -m preprocessing.run_preprocessing --mode k-way --dataset stats --R 25000
```

## Output Files
- `dict_vectors_k_way_join_{dataset}_{R}.pkl`
- `dict_vectors_two_way_join_{dataset}.pkl`

## Programmatic Usage

```python
from preprocessing import DegreeVectorBuilder

with DegreeVectorBuilder(dataset="stats", db_path="stats_db.db", mcv_path="data/mcv_stats") as builder:
    # K-way
    result = builder.run_pipeline(R=15000)

    # Two-way
    result = builder.run_pipeline_two_way()
```
