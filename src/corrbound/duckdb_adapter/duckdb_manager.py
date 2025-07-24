import duckdb
import os

from duckdb import DuckDBPyConnection

from corrbound.config.benchmark_schema import BenchmarkSchema
from corrbound.config.paths import CorrBoundPaths


class DatabaseManager:
    def __init__(self, benchmark_schema: BenchmarkSchema):
        """benchmark: str, e.g., "jobjoin", "joblight", "jobrange", "stats" """
        self.benchmark: str = benchmark_schema["name"]  # e.g., "jobjoin", "joblight", "jobrange", "stats"
        self.db_name: str = CorrBoundPaths.WORKLOAD_TO_DB_MAP[self.benchmark]
        self.duckdb_file: str = os.path.join(CorrBoundPaths.DATA_DIR, "duckdb", f"{self.db_name}_duckdb.db")
        self.benchmark_schema: BenchmarkSchema = benchmark_schema

        self.csv_data_dir: str = CorrBoundPaths.CSV_DATA_DIR_MAP[self.db_name]

    def create_or_load_db(self, read_only: bool = False) -> DuckDBPyConnection:
        if os.path.exists(self.duckdb_file):
            return duckdb.connect(database=self.duckdb_file, read_only=read_only)

        os.makedirs(os.path.dirname(self.duckdb_file), exist_ok=True)
        con: DuckDBPyConnection = duckdb.connect(database=self.duckdb_file, read_only=read_only)
        self.create_and_load_db_tables(con)
        self.create_db_indexes(con)
        return con

    def create_and_load_db_tables(self, con: DuckDBPyConnection):
        relations = self.benchmark_schema["relations"]
        relation_names = relations.keys()

        # create tables
        file_path = os.path.join(CorrBoundPaths.DATA_DIR, "sql_scripts", "duckdb", f"create_queries_{self.db_name}.sql")
        # read the whole file and execute it
        with open(file_path, "r") as f:
            con.sql(f.read())
        print("All tables created.")

        # import data into tables
        delimiter = "," if self.benchmark != "sm" else "|"

        # import data into tables
        for name in relation_names:
            insert_query = f"COPY {name} FROM '{CorrBoundPaths.DATA_DIR}/datasets/{self.csv_data_dir}/{name.lower()}.csv' WITH CSV QUOTE '\"' ESCAPE '\\' DELIMITER '{delimiter}';"
            con.execute(insert_query)
        print("All data inserted.")

    def create_db_indexes(self, con: DuckDBPyConnection):
        file_path = os.path.join(CorrBoundPaths.DATA_DIR, "sql_scripts", "duckdb", f"fkindexes_{self.db_name}.sql")
        with open(file_path, "r") as f:
            con.sql(f.read())
        print("All indices created. \n")
