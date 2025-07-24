# CorrBound

This code is part of the paper which introduces **CorrBound**, a pessimistic cardinality estimator for multijoin queries (acyclic or cyclic) with selection predicates. 
To compute upper bounds for query outputs, **CorrBound** uses *lp-norms* of degree sequences, statistics summarizing the intra-relation correlations, and (compressed) degree vectors to capture inter-relation correlations.


Note that this implementation extends [LpBound](https://github.com/fdbresearch/LpBound) and builds on top of the codebase provided by the authors of LpBound.

## Reproducing Experiments


This repository is designed for the full and transparent reproduction of the results in our paper. This section provides the high-level workflow and details the scope of what you can achieve.

### Overview

1.  **Environment Setup:** Begin with the [Setup](#setup) section to install all prerequisites, compile the C++ modules, and download the datasets. 
2.  **Running the Experiments:** Proceed to the [Running Experiments](#running-experiments) section to execute the scripts that correspond to the figures and tables in the paper.
3.  **Analyzing Results:** The generated data will be located in the `results/` directory. You can use the Jupyter `notebooks/` to analyze this data and plot the figures.


###  Experiments

The experiments are conducted to evaluate the accuracy, estimation time, pre-processing time, and memory requirements.

### Detailed Analyses

Beyond the core results, the code also supports the following detailed analyses:

Impact of compression / approximation on accuracy:
- CorrBound-d: Tensor Decomposition
- CorrBound-s: Sketches

## Repository Structure

CorrBound consists of several components that work together to estimate query cardinalities.

**Stage 1: Precomputation of Statistics, degree vectors, decomposition, and sketches**

In the offline stage, statistical summaries are computed. These include *lp-norms*, *intra-relation correlation* statistics, *degree vectors*, and *decompositions* and *sketches* of degree vectors.

**Stage 2: Cardinality Estimation**

During the estimate phase, the following procedures are performed:
1. Fetching the precomputed statistics and (compressed) degree vectors
2. Computing the generalized inner product using tensor decompositions or sketches
3. Construction of a Linear Program (LP) and solving of the LP
4. Returning the cardinality estimate based on the LP objective value

**Implementation Versions**

We provide two implementations:
- **Pure Python Version**: This version is provided for ease of setup and use. You can use it to estimate the cardinalities of the queries in the benchmarks.
- **C++ Accelerated Version**: This version is implemented in C++ for a significant speed advantage. The performance results reported in our paper were generated using this version.

**Note**: If you plan to benchmark our approach, especially when comparing estimation time, you **must** use the C++ Accelerated Version. 
Our scripts use the correct version of the code to generate the results.
See Running Experiments section for more details.

**Note**: The code does not check the validity of the inputs. Please use the scripts in the `benchmarks/experiments` directory to reproduce the results.

## File Structure

The project is organized into several key directories. Here is a high-level overview of the most important ones:

```bash
.
├── benchmarks/      # All assets to run experiments from the paper.
│  ├── experiments/  # Python scripts for each experiment (accuracy, time, etc.).
│  ├── schemas/      # JSON schema definitions for the databases.
│  └── workloads/    # SQL queries and metadata for each benchmark workload.
│
├── src/
│   └── corrbound/     # The core Python source code for the CorrBound library (adapted from LpBound).
│      ├── config/     # Main configuration files (e.g., corrbound_config.py).
│      ├── acyclic/    # Logic for acyclic queries (parsing, stats, LP construction).
│      ├── cyclic/     # Logic specific to cyclic queries.
│      ├── solver/     # Pure Python implementation of the LP formulation.
│      ├── cpp_solver/ # C++ implementation for the accelerated estimator.
│      ├── LpFlow/     # C++ implementation for the flow-based estimator.
│      └── utils/      # Shared utility functions.
│
├── notebooks/       # Jupyter notebooks for analysis and plotting results.
│
├── results/         # Contains the final experiment results (CSV files)
│
├── data/            # Scripts and instructions to download and set up datasets.
│
├── output/          # Default directory for intermediate generated files (e.g., SQL for stats).
│
└── pyproject.toml   # Project configuration and dependency management.
```

## Setup

Our code requires the following software to be installed:
- Python 3.11+
- `pyenv` (recommended for managing Python versions)
- `poetry` (for managing Python dependencies)
- A C++ compiler (e.g., GCC, Clang)
- `cmake`
- `PostgreSQL` (version 13.14)
- `duckdb` (version 0.10.1)

### Setup Datasets

We use three datasets in our experiments: DBLP, STATS, and IMDB. The first two datasets are available in the `data/datasets` directory. The IMDB dataset can be downloaded via the following command (which is in `data/download_imdb_data.sh`):

```bash
cd data/datasets
wget https://event.cwi.nl/da/job/imdb.tgz
mkdir imdb
mv imdb.tgz imdb/
tar zxvf imdb/imdb.tgz -C imdb
rm imdb/imdb.tgz
```

Our code expects certain file names in lowercase (e.g., `⁠postlinks.csv`). To ensure compatibility without renaming the original files, please create the following symbolic links:
```bash
cd data/datasets/stats/
ln -s postLinks.csv postlinks.csv
ln -s postHistory.csv posthistory.csv
```

### Setup Python Environment

We use Python 3.11 for our experiments. You can use `pyenv` to install Python 3.11. First, install `pyenv` and then install Python 3.11:

```bash
pyenv install 3.11
```

We use `poetry` to manage the dependencies of the project. You can install `poetry` using the following command:

```bash
pip install poetry
```

Then, install the dependencies using the following command:

```bash
poetry install 
```

### Setup C++ Accelerated Version

#### Install HiGHS Solver

Build the HiGHS solver from source. Make sure you compile the program in the directory `CorrBound/src/corrbound/cpp_solver`:

```bash
git clone https://github.com/ERGO-Code/HiGHS.git
cd HiGHS
cmake -S . -B build
cmake --build build
```

#### Install C++ json library

We use a minimal json library for C++ to handle the statistics and constraints of the LPs for the parallel implementation of CorrBound, adapted from LpBound. 
To integrate the [library](https://github.com/nlohmann/json), only a single header file `json.hpp` is required.
No dependencies or build system are needed.

Execute the following in the directory `CorrBound/src/corrbound/cpp_solver`:

```bash
git clone https://github.com/nlohmann/json.git
```

#### Compile CorrBoundC++ and set up estimation time experiments

Navigate to `CorrBound/src/corrbound/cpp_solver` and execute:

```bash
bash compile.sh
```

Now, set up the parallel implementation that we use for runtime experiments. Execute the following command in this directory `CorrBound/src/corrbound/cpp_solver/corrbound_parallel`:

```bash
wget -O input_data.zip 
unzip input_data.zip
rm input_data.zip 
rm -r __MACOSX
bash compile.sh
```


#### Compile FlowBound

Navigate to `CorrBound/src/cpp_solver/LpFlow` and execute:

```bash
poetry run python setup.py build_ext --inplace
```

### Setup PostgreSQL for Evaluation Time Experiments

For the evaluation time experiments, we use `PostgreSQL` version 13.14 to evaluate the runtime of the queries when `PostgreSQL` is injected with the estimated cardinalities of all subqueries of the queries.  To replicate the experiments, you need to install `PostgreSQL`, the `pg_hint_plan` extension, and create the databases from the datasets.

#### Install PostgreSQL and update configuration

Install `PostgreSQL` on your machine. We used `PostgreSQL` version 13.14. To install `PostgreSQL` on Ubuntu, use the following commands:

```bash
# Update package list
sudo apt update

# Install PostgreSQL 13
sudo apt install postgresql-13

# Start PostgreSQL service
sudo systemctl start postgresql
```

We modified the `postgresql.conf` file to set the shared memory to `4GB`, worker memory to `2GB`, OS cache size to `32GB`, and max parallel workers to `6`.

#### Install pg_hint_plan extension

We need the `pg_hint_plan` extension for `PostgreSQL` to inject the estimated cardinalities. To install the extension:

```bash
git clone https://github.com/ossc-db/pg_hint_plan.git
cd pg_hint_plan
git checkout PG13 # for PostgreSQL 13
sudo apt-get install make
sudo make
sudo make install
```

#### Create databases

The scripts to create the databases from the datasets are in the `datasets` directory. To create the databases, run the following commands:

```bash
cd data
bash create_job_benchmark.sh  # for job* benchmarks
bash create_stats_benchmark.sh  # for stats benchmark
```

## Running Experiments

The scripts for the experiments are in the `benchmarks/experiments` directory. The experiment results that we present in the paper are stored in the `results` directory. Re-running the experiments (with different parameters) will overwrite the results. The Jupyter notebooks used to generate the plots are stored in the `notebooks` directory.

We explain how to reproduce the experiments in **Section 7.2 & 7.3** of the paper.

### Section 7.2 & 7.3: Estimation Errors 

**Figure 1 & 2**: Estimation errors for acyclic (`job-light`, `stats`) and cyclic (`subgraph-matching`) benchmarks

Run the following scripts to reproduce the accuracy experimental results:

```bash
poetry run python experiments/accuracy_acyclic_tensor.py # run experiments using CorrBound-d and CorrBound-e
poetry run python experiments/accuracy_acyclic_sketches.py # run experiments using CorrBound-s

poetry run python experiments/accuracy_cyclic.py
```


#### Data Preparation
1. Our program uses `DuckDB 0.10.1` to generate the statistics for the benchmark. When the script is run for the first time, it will create a DuckDB database at `data/duckdb/{DB}_duckdb.db` and import the data using the SQL scripts in the `data/sql_script/duckdb` directory. 

#### Generating Statistics
2. Identification of MCVs
3. Creation of lp-norm statistics 
4. Computation of intra-relation statistics
5. Extraction of degree vectors
6. Decomposition of degree tensor
7. Creation of sketches

#### Estimating Cardinalities
8. The script reads and parses the queries in the `benchmarks/workloads/`, and generates the linear programs for the queries. The linear programs are dumped in `output/lp_programs`.
9. The script uses the lp solver to estimate the cardinalities of the queries. The results are stored in `results/accuracy_acyclic` and `results/accuracy_cyclic`.


### Section 7.4: Estimation Times (Table 1)

We evaluate the time taken by CorrBound to estimate the cardinalities of the queries. To run the estimation time experiments, use the following command:

```bash
poetry run python experiments/estimation_time.py
```

The script reads the pre-generated lp-programs for the queries stored in `src/corrbound/cpp_solver/corrbound_parallel`, initializes the solver, constructs the LP instances, and estimates the cardinalities of the queries. The results are stored in `results/estimation_time`. The estimation time is measured in two ways:
1. The cardinalities of all subqueries for a benchmark are computed sequentially and the estimation time per subquery is reported
2. The cardinalities of all subqueries of a benchmark query are computed in parallel and the estimation time for all subqueries of a query is reported

The results of the experiments are in Table 2 in the paper. The notebook `estimation_time.ipynb` in the `notebooks` directory is used to generate the data for Table 2.

### Section 7.5: Precomputation time and space requirements (Table 2)

We evaluate the precomputation time and space requirements of CorrBound by measuring the number of lp-norms, decompositions, or sketches stored on disk or in the database. To run the space requirements experiments, use the following command:

```bash
poetry run python benchmarks/experiments/space_usage.py
```

The results are stored in `results/space_usage`.

## Citation

If you use this code in your research, please cite our paper (upcoming).
Please also cite the paper and code from [LpBound](https://dl.acm.org/doi/10.1145/3725321) which is the foundation of CorrBound.
