#!/usr/bin/env python3
"""
execute_sqls.py

1) Builds/loads a DuckDB database connection via DatabaseManager.
2) Generates the Lp-norm SQL commands from sql_generation.py for the chosen benchmark.
3) Executes them one by one, measuring time per 'tag'.
4) Prints a time breakdown.

Usage:
  python execute_sqls.py
"""

import itertools
from corrbound.config.corrbound_config import CorrBoundConfig
from corrbound.join_corr.sql_join_corr_norm_table import create_join_corr_norms_table_if_not_exists

# from corrbound.acyclic.stat_generator.sm_experiments import generate_sm_commands
from corrbound.config.paths import CorrBoundPaths
from corrbound.config.benchmark_schema import load_benchmark_schema
from corrbound.acyclic.stat_generator.sql_utils import SqlCommand
from corrbound.duckdb_adapter.duckdb_manager import DatabaseManager

from corrbound.join_corr.sql_mcv_corr_norms import mcv_agg_sql
from corrbound.join_corr.sql_no_pred_corr_norms import no_pred_agg_sql
from corrbound.join_corr.sql_non_mcv_corr_norms import non_mcv_agg_sql
from corrbound.join_corr.sql_range_corr_norms import range_agg_sql
from corrbound.utils.sql_execution import execute_with_timing, write_commands_to_file


def create_join_corr_norms(corrbound_config: CorrBoundConfig) -> dict[str, float]:

    schema_data = load_benchmark_schema(corrbound_config)

    # 2) Build or load the DB connection
    #    The DatabaseManager references config.DATA_DIR, etc.
    db_manager = DatabaseManager(benchmark_schema=schema_data)
    con = db_manager.create_or_load_db(read_only=False)

    # 3) Generate the stats
    commands: list[SqlCommand] = generate_join_corr_norms(corrbound_config)

    # 3a) write the commands to a file for inspection
    sql_file = CorrBoundPaths.JOIN_CORR_NORM_SQL_DIR / f"{corrbound_config.benchmark_name}_join_corr_norms.sql"
    write_commands_to_file(commands, str(sql_file))
    print(f"Done. See {CorrBoundPaths.JOIN_CORR_NORM_SQL_DIR} for all generated SQL statements.")

    # 4) Execute with timing
    times_dict = execute_with_timing(commands, con)

    # 5) Print a breakdown
    print("=== Execution Time Breakdown by Tag ===")
    overall_time = sum(times_dict.values())
    # sort by the values
    items = [item for item in sorted(times_dict.items(), key=lambda x: x[1], reverse=True)]
    for tag, total_time in items:
        print(f"{tag}: {total_time:.3f} seconds -- {total_time * 100 / overall_time:.3f}%")
    print(f"Total time: {overall_time:.3f} seconds")

    con.close()

    return times_dict


### --------------------------------------------------------------------------
### Main driver: generate_join_corr_norms
### --------------------------------------------------------------------------


def generate_join_corr_norms(lpnorm_config: CorrBoundConfig) -> list[SqlCommand]:
    """
    Return a list of structured SQL commands for the given benchmark config.
    We'll parse the JSON from lpnorm_config.schema_path, then build aggregator queries.

    Steps:
      - Load the schema dict
      - For each relation:
          * Possibly do FK->PK join creation if specified
          * No-predicate aggregator => Lp
          * MCV aggregator => Lp
          * Non-MCV aggregator => Lp
          * Range aggregator => Lp
      - Return a combined list of {sql, tag} dicts
    """
    schema_data = load_benchmark_schema(lpnorm_config)

    relations = schema_data["relations"]
    join_vars = schema_data["join_variables"]
    eq_pred_vars = schema_data["equality_predicate_variables"]
    range_pred_vars = schema_data["range_predicate_variables"]
    fk_pk_joins = schema_data["fk_pk_joins_dict"]

    all_cmds: list[SqlCommand] = []

    # 1) Create the norms table
    create_norms_table_cmd = create_join_corr_norms_table_if_not_exists(lpnorm_config)
    all_cmds.append(create_norms_table_cmd)

    # 2) For each relation, if it has multiple join variables, create the correlation between each pair of join variables
    for rel_name in relations:

        # check if the relation has multiple join variables
        if len(join_vars[rel_name]) == 1:
            continue

        # create the correlation between each pair of join variables
        # the order of the join variables is not important
        for jv1, jv2 in itertools.combinations(join_vars[rel_name], 2):

            # order jv1, jv2 by lexicographic order
            jv1, jv2 = sorted([jv1, jv2])
            print(f"Generating correlation for {rel_name}.{jv1}, {rel_name}.{jv2}")

            # No predicate aggregator
            agg_no_pred_cmds = no_pred_agg_sql(
                joined_table_name=rel_name,
                rel_name=rel_name,
                jv1=jv1,
                jv2=jv2,
                aggregator_type="NOPRED",
                cfg=lpnorm_config,
            )
            all_cmds.extend([agg_no_pred_cmds])

            # MCV aggregator
            if rel_name in eq_pred_vars:
                for pred_col in eq_pred_vars[rel_name]:
                    mcv_table_name = f"{rel_name}_{pred_col}_mcv"
                    agg_mcv_cmds = mcv_agg_sql(
                        joined_table_name=rel_name,
                        rel_name=rel_name,
                        jv1=jv1,
                        jv2=jv2,
                        aggregator_type="MCV",
                        cfg=lpnorm_config,
                        mcv_table_name=mcv_table_name,
                        pk_pred_col=pred_col,
                        is_fk_pk_join=False,
                    )
                    all_cmds.extend([agg_mcv_cmds])

                    # Non-MCV aggregator
                    agg_non_mcv_cmds = non_mcv_agg_sql(
                        joined_table_name=rel_name,
                        rel_name=rel_name,
                        jv1=jv1,
                        jv2=jv2,
                        aggregator_type="NON_MCV",
                        cfg=lpnorm_config,
                        mcv_table_name=mcv_table_name,
                        pk_pred_col=pred_col,
                        is_fk_pk_join=False,
                    )
                    all_cmds.extend([agg_non_mcv_cmds])

            # Range aggregator
            if rel_name in range_pred_vars:
                for pred_col in range_pred_vars[rel_name]:
                    histogram_table_name = f"{rel_name}_{pred_col}_histogram"
                    agg_range_cmds = range_agg_sql(
                        joined_table_name=rel_name,
                        rel_name=rel_name,
                        jv1=jv1,
                        jv2=jv2,
                        aggregator_type="RANGE",
                        cfg=lpnorm_config,
                        histogram_table_name=histogram_table_name,
                        pk_pred_col=pred_col,
                        is_fk_pk_join=False,
                    )
                    all_cmds.extend([agg_range_cmds])

            # FK->PK join
            if rel_name in fk_pk_joins:
                for join_info in fk_pk_joins[rel_name]:
                    pk_rel = join_info["pk_relation"]
                    fk_col = join_info["fk"]
                    pk_col = join_info["pk"]

                    joined_table_name = f"{rel_name}_{fk_col}_{pk_col}_{pk_rel}"

                    # EQUALITY preds on the pk_rel
                    if pk_rel in eq_pred_vars:
                        for pred_col in eq_pred_vars[pk_rel]:
                            mcv_table_name = f"{pk_rel}_{pred_col}_mcv"
                            agg_mcv_cmds = mcv_agg_sql(
                                joined_table_name=joined_table_name,
                                rel_name=rel_name,
                                jv1=jv1,
                                jv2=jv2,
                                aggregator_type="FKPK_MCV",
                                cfg=lpnorm_config,
                                mcv_table_name=mcv_table_name,
                                pk_pred_col=pred_col,
                                is_fk_pk_join=True,
                                fk_rel=rel_name,
                                pk_rel=pk_rel,
                                fk_col=fk_col,
                                pk_col=pk_col,
                            )
                            all_cmds.extend([agg_mcv_cmds])

                            agg_non_mcv_cmds = non_mcv_agg_sql(
                                joined_table_name=joined_table_name,
                                rel_name=rel_name,
                                jv1=jv1,
                                jv2=jv2,
                                aggregator_type="FKPK_NON_MCV",
                                cfg=lpnorm_config,
                                mcv_table_name=mcv_table_name,
                                pk_pred_col=pred_col,
                                is_fk_pk_join=True,
                                fk_rel=rel_name,
                                pk_rel=pk_rel,
                                fk_col=fk_col,
                                pk_col=pk_col,
                            )
                            all_cmds.extend([agg_non_mcv_cmds])

                    # RANGE preds on the pk_rel
                    if pk_rel in range_pred_vars:
                        for pred_col in range_pred_vars[pk_rel]:
                            histogram_table_name = f"{pk_rel}_{pred_col}_histogram"
                            agg_range_cmds = range_agg_sql(
                                joined_table_name=joined_table_name,
                                rel_name=rel_name,
                                jv1=jv1,
                                jv2=jv2,
                                aggregator_type="FKPK_RANGE",
                                cfg=lpnorm_config,
                                histogram_table_name=histogram_table_name,
                                pk_pred_col=pred_col,
                                is_fk_pk_join=True,
                                fk_rel=rel_name,
                                pk_rel=pk_rel,
                                fk_col=fk_col,
                                pk_col=pk_col,
                            )
                            all_cmds.extend([agg_range_cmds])

    return all_cmds
