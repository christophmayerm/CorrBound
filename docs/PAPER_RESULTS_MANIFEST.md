# Contents of `results/paper/`

`results/paper/` holds the result files of the paper's experiments, with the file names and column
names of `results/reproduced/`. `scripts/make_figures.py` and `scripts/make_tables.py` read them with
`--source paper`. Estimate files have the columns `QueryID,<method>_Estimate`.

## `accuracy_acyclic/` (Fig 1, Tables 1-2)

Per benchmark (`joblight/`, `stats/`):

| files | contents |
|---|---|
| `corrbound_d_<bench>_R<R>.csv` | CorrBound-d estimates per query, for the ranks R of the experiments (JOBlight: R=250000, 9000000; STATS: R=5000 ... 30000, 9000000) |
| `corrbound_e_<bench>.csv` | CorrBound-e estimates |
| `corrbound_s_<bench>_r5_c<c>.csv` | CorrBound-s estimates (sketch with 5 rows and c columns; JOBlight c=4096, STATS c=512, plus c=16384) |
| `gip_time_corrbound_{d,s}_<bench>_*.json` | GIP (generalized inner product) time per query, in seconds |
| `ucisketch_<bench>_r5_c100000.csv` | UCISketch 5x100000 estimates and estimation time (ms) |
| `{lpbound,safebound,postgres,duckdb,dbx,factorjoin,flat,neurocard,truecardinality}_<bench>.csv` | estimates of the other methods and the true cardinalities |
| `joblight/{bayescard,deepdb}_joblight.csv` | BayesCard and DeepDB estimates (JOBlight only) |
| `joblight/subqueries/<method>_joblight_subqueries.csv` | estimates of all connected subqueries of the 70 JOBlight queries (`QueryID,SubqueryID,Tables,<method>_Estimate`), for TrueCard, LpBound, Postgres, SafeBound, BayesCard, FactorJoin and DBX; input of the PostgreSQL experiment |

## `accuracy_cyclic/` (Fig 2)

`{corrbound_e,lpbound,postgres,duckdb,dbx,truecardinality}_dblp.csv`: estimates per DBLP cyclic query
(`query,estimate`; the LpBound file also has `time_s`).

## `sketch_prefiltered/stats/` (Fig 3)

`corrbound_s_stats_r5_c<c>.csv` and `ucisketch_stats_r5_c<c>.csv` for c = 1000, 10000, 100000,
1000000: CorrBound-s and UCISketch estimates on pre-filtered input.

## `precompute/` (Table 2, Fig 4)

Per benchmark: `sizes.json` (sizes of the CorrBound-d tensor pickles per rank, in MB),
`sketch_sizes_r5_c<c>.json` (CorrBound-s sketch size, MB) and `sketch_time_r5_c<c>.json` (seconds per
statistics step; the sketch build time is `sketch_hash_sketches_generation`).

## `estimation_time/raw_lpbound_paper/` (Table 1)

LP timing files of the LpBound C++ HiGHS runner (times in ns).

## `evaluation_time/joblight/` (Fig 5)

`<method>_evaluation_time.csv` (`QueryID,Runtime` in seconds): end-to-end PostgreSQL evaluation time of
the 70 JOBlight queries with the estimates of TrueCard, LpBound, Postgres, SafeBound, BayesCard,
FactorJoin and DBX injected.

## `paper_numbers.json`

Numbers transcribed from the paper: Table 1, Table 2, the Fig 4 labels and a few other printed numbers.
