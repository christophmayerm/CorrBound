# Third-party notices

CorrBound itself is under the MIT license in [`LICENSE`](LICENSE), except the two classes of
`src/corrbound/sketches/hash_functions.py` listed below (non-commercial license). This file lists the code
it is derived from or uses, and where each license text lives.

| component | how it is used | license | license text |
|---|---|---|---|
| LpBound (<https://github.com/fdbresearch/LpBound>) | CorrBound is built on its code base | MIT | below |
| HiGHS v1.7.2 (<https://github.com/ERGO-Code/HiGHS>) | cloned and built by `scripts/build_cpp.sh` into `third_party/HiGHS/` (not in git) | MIT, Copyright (c) 2024 HiGHS | `third_party/HiGHS/LICENSE.txt` after the clone |
| nlohmann/json 3.12.0 (<https://github.com/nlohmann/json>) | vendored header-only library in `third_party/nlohmann/` | MIT, Copyright (c) 2013-2025 Niels Lohmann; see the components below | [`third_party/nlohmann/LICENSE.MIT`](third_party/nlohmann/LICENSE.MIT) |
| ... Google Abseil code in nlohmann/json (`third_party/nlohmann/detail/meta/cpp_future.hpp`, marked "CODE FROM GOOGLE ABSEIL") | part of the vendored headers | Apache License 2.0, Copyright 2018 The Abseil Authors | [`third_party/nlohmann/LICENSES/Apache-2.0.txt`](third_party/nlohmann/LICENSES/Apache-2.0.txt) (the standard text, as in nlohmann/json's `LICENSES/` directory) |
| ... Hedley (`third_party/nlohmann/thirdparty/hedley/`) | part of the vendored headers | CC0-1.0 (public domain dedication), Evan Nemerson; relicensed as MIT in nlohmann/json's SPDX headers | [`third_party/nlohmann/LICENSES/CC0-1.0.txt`](third_party/nlohmann/LICENSES/CC0-1.0.txt) |
| ... Grisu2 (`third_party/nlohmann/detail/conversions/to_chars.hpp`, Florian Loitsch) and the UTF-8 decoder (`third_party/nlohmann/detail/output/serializer.hpp`, Björn Hoehrmann) | part of the vendored headers | MIT (SPDX headers of the files) | [`third_party/nlohmann/LICENSE.MIT`](third_party/nlohmann/LICENSE.MIT) |
| pg_hint_plan `REL13_1_3_11` (<https://github.com/ossc-db/pg_hint_plan>) | cloned and built inside the optional PostgreSQL image (`docker/postgres/Dockerfile`); not in git | BSD-3-Clause-style, Copyright (c) 2012-2025 NIPPON TELEGRAPH AND TELEPHONE CORPORATION | its `COPYRIGHT` file |
| kwisehash, part of fast-multi-join-sketch (<https://github.com/mikeheddes/fast-multi-join-sketch>) | optional (CorrBound-s only): cloned at a pinned commit and built by `scripts/setup_sketches.sh` into `build/` (not in git). An image built with `WITH_SKETCHES=1` contains it | non-commercial "Software License, Commercial reservation": no commercial use or distribution | its `LICENSE` file (a verbatim copy: [`src/corrbound/sketches/LICENSE-fast-multi-join-sketch`](src/corrbound/sketches/LICENSE-fast-multi-join-sketch)) |
| `SignHash` and `BinHash` in [`src/corrbound/sketches/hash_functions.py`](src/corrbound/sketches/hash_functions.py) (CorrBound-s) | **in git**: adapted from the classes of the same names in fast-multi-join-sketch's `experiment.py` (commit c66c148); the file header states the origin, the changes and their dates | the same non-commercial license (Copyright (c) 2020 The Regents of the University of California), **not MIT**: non-commercial use and redistribution only | [`src/corrbound/sketches/LICENSE-fast-multi-join-sketch`](src/corrbound/sketches/LICENSE-fast-multi-join-sketch) (verbatim) |
| UCISketch estimates | `output/uci_sketches_precomputed/*.csv`: per-query outputs of the fast-multi-join-sketch code, run by the authors | outputs of the code above | – |

## Datasets and workloads

The repository ships (and the Docker image copies) the following third-party data. They are not
covered by this repository's MIT license; each keeps the terms of its source. Please cite the sources
if you use them.

| data | in this repository | source and citation | terms |
|---|---|---|---|
| STATS (Stats Stack Exchange network dataset, 8 relations, 38 MB) | `data/datasets/stats/*.csv` | Stack Exchange data dump of stats.stackexchange.com, as prepared by Han et al. (STATS-CEB, PVLDB 15(4), 2021; the paper's [20]); also J. Motl and O. Schulte, *Stats Stack Exchange Network Dataset*, CTU Prague Relational Learning Repository (the paper's [36]) | Stack Exchange publishes its data dump under CC BY-SA (attribution required) |
| STATS workload (146 queries) and its subqueries | `benchmarks/workloads/stats/` | STATS-CEB, Han et al., *Cardinality Estimation in DBMS: A Comprehensive Benchmark Evaluation*, PVLDB 15(4), 2021 | see the source |
| JOB-light workload (70 queries) and its subqueries | `benchmarks/workloads/joblight/` | Kipf et al., *Learned Cardinalities*, CIDR 2019 (a subset of the Join Order Benchmark, Leis et al., VLDB J. 27(5), 2018; the paper's [33]) | see the source |
| IMDB (21 relations, 3.7 GB) | **not shipped**: downloaded by `scripts/setup_data.sh` from <https://event.cwi.nl/da/job/imdb.tgz> or, as a fallback, from an identical copy at <https://seafile.ifi.uzh.ch/f/adf40e809b1d413b88d8/?dl=1> (SHA-256 `25f9d893c54f903366e0c263f88db0d429dbc2b159d4987ebc1e203242a7e988`) | the IMDB data of the Join Order Benchmark (Leis et al.) | IMDb's terms (non-commercial use) |
| DBLP graph (edge 26.8 MB + vertex 3.5 MB relations) | `data/datasets/dblp/*.csv` | derived from the dblp computer science bibliography (<https://dblp.org>), as used by Sun and Luo, *In-Memory Subgraph Matching: An In-depth Study*, SIGMOD 2020 (the paper's [44]) | see dblp's terms |
| SM workload (400 cyclic subgraph-matching queries) | `benchmarks/workloads/subgraph_matching/dblp/` | Sun and Luo, SIGMOD 2020 (the query graphs); the SQL form comes from the LpBound code base (SIGMOD 2025) | see the source |
| MCV/histogram CSVs | `data/datasets/mcvs/` | computed by the authors from the datasets above | as the datasets |
| competitor estimates and true cardinalities | `results/paper/` | outputs of the systems named in [`docs/PAPER_RESULTS_MANIFEST.md`](docs/PAPER_RESULTS_MANIFEST.md) | – |

The native C pipeline (`src/corrbound/native/`) and the C++ LP runner
(`src/corrbound/cpp_solver/corrbound_parallel/`) were ported from the authors' unpublished follow-up
prototype (same authors); they are covered by this repository's MIT license.

## LpBound

```
MIT License

Copyright (c) 2025 Haozhe Zhang, Christoph Mayer, Mahmoud Abo Khamis, Dan Olteanu, Dan Suciu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
