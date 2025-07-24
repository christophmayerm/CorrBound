from pathlib import Path
import sys


class CorrBoundPaths:

    # Base paths
    CORRBOUND_DIR: Path = Path(__file__).resolve().parent
    PROJ_ROOT_DIR: Path = CORRBOUND_DIR.parent.parent.parent

    DATA_DIR: Path = PROJ_ROOT_DIR / "data"
    DATASETS_DIR: Path = DATA_DIR / "datasets"

    BENCHMARKS_DIR: Path = PROJ_ROOT_DIR / "benchmarks"
    WORKLOADS_DIR: Path = BENCHMARKS_DIR / "workloads"
    SCHEMAS_DIR: Path = BENCHMARKS_DIR / "schemas"

    OUTPUT_DIR: Path = PROJ_ROOT_DIR / "output"
    RESULTS_DIR: Path = PROJ_ROOT_DIR / "results"

    GENERATED_SQL_DIR: Path = OUTPUT_DIR / "statistics_sql"
    JOIN_CORR_NORM_SQL_DIR: Path = OUTPUT_DIR / "join_corr_norm_sql"

    SKETCHES_DIR: Path = OUTPUT_DIR / "sketches"

    # Database configuration -- change these to match your setup
    DB_PORT: int = 5434

    # map from benchmark to postgres database name
    # this is used by some experiments to map the benchmark name to a database name
    DB_NAME_DICT: dict[str, str] = {
        "jobjoin": "imdb",
        "joblightranges": "imdblightranges",
        "joblight": "imdblight",
        "stats": "stats",
    }

    CSV_DATA_DIR_MAP: dict[str, str] = {
        "imdb": "imdb",
        "joblight": "imdb",
        "jobrange": "imdb",
        "stats": "stats",
        "sm": "sm",
    }

    # map from benchmark to database name for groupby queries
    GROUPBY_DB_NAME_DICT: dict[str, str] = {
        "jobjoin": "imdb",
        "joblightranges": "imdb",
        "joblight": "imdb",
        "stats": "stats",
    }

    # Other configurations
    WORKLOAD_TO_DB_MAP: dict[str, str] = {
        "jobjoin": "imdb",
        "joblight": "joblight",
        "jobrange": "jobrange",
        "stats": "stats",
    }

    @classmethod
    def ensure_directories(cls):
        """Ensure all necessary directories exist."""
        cls.DATA_DIR.mkdir(exist_ok=True)
        cls.DATASETS_DIR.mkdir(exist_ok=True)
        cls.BENCHMARKS_DIR.mkdir(exist_ok=True)
        cls.WORKLOADS_DIR.mkdir(exist_ok=True)
        cls.OUTPUT_DIR.mkdir(exist_ok=True)
        cls.RESULTS_DIR.mkdir(exist_ok=True)
        cls.GENERATED_SQL_DIR.mkdir(exist_ok=True)
        cls.JOIN_CORR_NORM_SQL_DIR.mkdir(exist_ok=True)
        cls.SKETCHES_DIR.mkdir(exist_ok=True)

    @classmethod
    def setup_python_path(cls):
        """Add the project root to Python path if it's not already there."""

        proj_paths = [str(p) for p in [cls.PROJ_ROOT_DIR, cls.CORRBOUND_DIR]]
        for proj_path in proj_paths:
            if proj_path not in sys.path:
                sys.path.insert(0, proj_path)


# Ensure directories exist when the module is imported
CorrBoundPaths.ensure_directories()

# Set up Python path
CorrBoundPaths.setup_python_path()
