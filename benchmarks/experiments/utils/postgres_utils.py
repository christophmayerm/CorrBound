import re
import os
import psycopg2
from datetime import datetime

from CorrBound.acyclic.config import config


def get_dbConn(benchmark, groupby=False) -> "DatabaseConnection":
    # get the db name for the benchmark
    db_name = config.DB_NAME_DICT[benchmark] if not groupby else config.GROUPBY_DB_NAME_DICT[benchmark]

    return create_db_conn(db_name)


def create_db_conn(dbName="IMDB"):
    conn = psycopg2.connect(dbname=dbName, port=config.DB_PORT)
    conn.set_session(autocommit=True)
    conn.cursor().execute("Load 'pg_hint_plan';")
    dbConn = DatabaseConnection(conn, dbName)
    return dbConn


def reset_cache():
    os.system("sudo sh -c '/usr/bin/echo 3 > /proc/sys/vm/drop_caches'")
    os.system("sudo systemctl restart postgresql-13")


def make_sql_count_star(query):
    # replace the * in the select clause with count(*)
    query = re.sub(r"SELECT \* FROM", "SELECT COUNT(*) FROM", query)
    return query


class JoinHint:
    def __init__(self, tables, rowEstimate):
        self.tables = tables
        self.rowEstimate = rowEstimate


class DatabaseConnection:

    def __init__(self, pgConnection, dbName):
        self.conn = pgConnection
        self.dbName = dbName

    def reset(self):
        self.conn.close()
        self.conn = create_db_conn(self.dbName).conn

    def executeQueryWithHints(self, sql, hints=[], countStar=False):
        """
        Execute the query and return the runtime
        """
        cursor = self.conn.cursor()
        query = "/*+\n"
        for hint in hints:
            query += "Rows("
            for table in hint.tables:
                query += table.lower() + " "
            query += "#" + str(min(8223372036854775800, hint.rowEstimate)) + ")\n"
        query += "*/\n"

        if countStar:
            sql = make_sql_count_star(sql)
        query += sql
        # print(query)
        runtimeStart = datetime.now()
        cursor.execute(query)
        runtimeEnd = datetime.now()

        # actual = cursor.fetchone()[0]
        # actualInt = int(actual)
        return (runtimeEnd - runtimeStart).total_seconds()

    def executeQuery(self, query):
        # print(f"Executing query: {query}")
        cursor = self.conn.cursor()
        cursor.execute(query)

    def getSizeEstimate(self, joinQueryGraph):
        query = joinQueryGraph.getSQLQuery()
        cursor = self.conn.cursor()
        query = "EXPLAIN " + query
        cursor.execute(query)
        results = cursor.fetchone()[0]
        estimate = int(re.findall(r"rows=(\d*)", results)[0])
        return estimate

    def getSizeEstimateSQL(self, query):
        cursor = self.conn.cursor()
        query = "EXPLAIN " + query
        # print(query)
        cursor.execute(query)
        all_results = cursor.fetchall()
        # for row in all_results:
        #     print(row)
        results = all_results[0][0]

        # results = cursor.fetchone()[0]
        # print(f"Results: {results}")
        estimate = int(re.findall(r"rows=(\d*)", results)[0])
        return estimate

    def changeStatisticsTarget(self, target):
        query = "ALTER SYSTEM SET default_statistics_target=" + str(target) + ";"
        cursor = self.conn.cursor()
        cursor.execute(query)
        query = "SELECT pg_reload_conf();"
        cursor.execute(query)
        self.runAnalyze()

    def runAnalyze(self):
        cursor = self.conn.cursor()
        query = "ANALYZE;"
        cursor.execute(query)
        query = "VACUUM FULL pg_statistic;"
        cursor.execute(query)
        query = "VACUUM FULL pg_statistic_ext_data;"
        cursor.execute(query)

    def memory(self):
        query = "SELECT pg_total_relation_size('pg_statistic')+pg_total_relation_size('pg_statistic_ext_data');"
        cursor = self.conn.cursor()
        cursor.execute(query)
        memory = cursor.fetchone()[0]
        return int(memory)

    def close(self):
        self.conn.close()
