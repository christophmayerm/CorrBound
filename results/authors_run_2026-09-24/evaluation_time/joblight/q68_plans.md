# JOBlight-Q68 plans under injected estimates (paper Table 3)

Server: PostgreSQL 18.3, pg_hint_plan 1.8.0, database `imdb`; estimates: `reproduced`; time = mean of 3 run(s) of `SELECT COUNT(*)` (client wall clock); EA = EXPLAIN ANALYZE execution time. Paper: PostgreSQL 13.14.

| Estimator | Paral. | Join order | Join operators | Time (s) | EA (s) | Paper join order | Paper join operators | Paper time (s) |
|---|---|---|---|---|---|---|---|---|
| TrueCard | off | mk,t,ci,mi,mc | NL, NL, NL, NL | 0.309 | 0.486 | mk,t,ci,mi,mc | NL, NL, NL, NL | 0.186 |
| CorrBound-d | off | mk,t,ci,mi,mc | NL, NL, NL, HASH(mk,t,ci,mi) | 0.601 | 0.988 | mk,t,ci,mi,mc | NL, NL, NL, HASH(mk,t,ci,mi) | 0.409 |
| LpBound | off | mk,t,mi,ci,mc * | NL, NL, NL, HASH(mc) | 1.150 | 1.522 | mk,t,ci,mi,mc | NL, NL, NL, HASH(mc) | 0.759 |
| Postgres | off | mk,mc,t,mi,ci | NL, NL, NL, NL | 6.690 | 7.093 | mk,mc,t,mi,ci | NL, NL, NL, NL | 4.291 |
| TrueCard | on | mk,t,ci,mi,mc | NL, NL, NL, NL | 0.297 | 0.475 | mk,t,ci,mi,mc | NL, NL, NL, NL | 0.194 |
| CorrBound-d | on | mk,t,ci,mi,mc | NL, NL, NL, pHASH(mk,t,ci,mi) | 0.297 | 0.403 | mk,t,ci,mi,mc | NL, NL, NL, pHASH(mk,t,ci,mi) | 0.459 |
| LpBound | on | t,mk,mi,ci,mc * | pMERGE, pNL, pNL, pHASH(mc) * | 0.717 | 0.887 | mk,t,ci,mi,mc | NL, NL, NL, pHASH(mc) | 0.675 |
| Postgres | on | mk,mc,t,mi,ci | NL, NL, NL, NL | 4.868 | 4.982 | mk,mc,t,mi,ci | NL, NL, NL, NL | 4.268 |

`*` = differs from the paper's row.
