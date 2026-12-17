# Advanced Database Systems 2026: LanceDB benchmark

Group 07: Zuzanna Jarlaczyńska, Tomasz Strycharz. Course: Advanced Database Systems 2026.

Vector-search benchmark of **LanceDB** (open-source, embedded) on five datasets (`cohere-small-100k`, `nytimes-256-angular`,
`pubmed-arxiv`, `glove-200-angular`, `ccnews-nomic-768-normalized`; the optional `uform-wiki-1m` is not part of the main run).
The database runs in its own container behind a stateless HTTP wrapper, and a separate client container runs the agreed
`db load | exec | clean | test` commands, as agreed in class for all databases, embedded ones included. Containers are run with **Podman**.

## 1. Choice of technology

LanceDB is an embedded vector database built on the Lance columnar format and Apache Arrow (pinned `0.42.1`). It runs inside the
calling process and keeps its tables in a local directory, like SQLite or DuckDB, so there is no database server to install.

- The schema is defined in code (an Arrow schema) instead of SQL `CREATE TABLE`: `id: int64`, `vector: fixed_size_list<float32>[dim]`.
- **No index is created.** The agreed rule is: if the technology can run queries without an index, run all of them without one.
  LanceDB searches an unindexed table by an exact flat scan, so every result is exact (recall 1.0) and the latencies of all
  groups are comparable at the same accuracy. The price is speed: one search scans the whole table (about 0.1 s on glove-200).
- A database is a folder (`DB_URI`); each table is a subfolder `<name>.lance/` with `data/` (immutable Lance fragment files),
  `_versions/` (one manifest per table version) and `_transactions/`. Every write creates a new version and old files stay on disk
  until `optimize(cleanup_older_than=0)`, which `db load` runs, so the folder holds only the live data.
- All datasets use the one table `vectors`, loaded one at a time. The loaded dataset is recorded in `<DB_URI>/loaded_dataset.txt`;
  the distance metric of each dataset (cosine for all) is configured in `src/lancedb_bench/config.py`.

## 2. Architecture

```
 db container                                          benchmark container (client)
 +---------------------------------------+  HTTP :8000  +-----------------------------------+
 | /data: datasets (read-only)           | <----------- | db load | exec | clean | test     |
 | /db: LanceDB directory                |  /load /clean| /data:ro   datasets, test plans   |
 | Stateless FastAPI wrapper (server.py) |  /goal/{n}   | /workspace/queries:ro  inputs     |
 | embedded LanceDB, no index            |  /search     | /results: test_<dataset>_<t>.csv  |
 | cgroup CPU/RAM meter (measure.py)     | -----------> | times every step, no lancedb      |
 +---------------------------------------+              +-----------------------------------+
```

- The **db container** (`compose.yaml`, service `db`) holds the embedded database and exposes `/load` (runs `scripts/load.py`),
  `/clean`, `/goal/{n}` (queries 2-12), `/search` (one kNN search, used by query 1), `/measure/start|stop` and `/health`.
- The **benchmark container** (service `benchmark`) has no database engine. It reads the input files and the test plan, sends the
  vectors to the wrapper over HTTP, times every step on its own clock, and writes the results CSV.
- No CPU or memory limits are set: the course server has 64 GB RAM, about 100 GB disk and many cores, so nothing is capped where it
  is not needed (and rootless Podman there has no `cpuset` controller).

## 3. Prerequisites

- Linux with **Podman** and `podman compose` (the course server has them). macOS works too, with a running Podman machine.
- Natively, without containers (development only): Python 3.12 and [`uv`](https://docs.astral.sh/uv/).
- The datasets, as `<dataset>/{train.csv, test.csv, ground_truth.csv}`: on the course server they are in `~/ADB`; elsewhere
  `scripts/download.py` fetches them from the Hugging Face repo `zuzaj/ADB` (the five `train.csv` files are about 14.4 GB).
  Disk for the database: roughly the raw float32 size of one dataset (the table is replaced on every `db load`).

## 4. Installation and setup

```bash
git clone ssh://git@gitlab.kis.agh.edu.pl:2222/ads-2026/07-tomasz-strycharz-zuzanna-jarlaczynska.git
cd 07-tomasz-strycharz-zuzanna-jarlaczynska
export DATA_HOST=~/ADB                       # the folder with the datasets (default: ./data)
export COMPOSE_PROJECT_NAME=lancedb07        # on the shared server: your own project name
podman compose build
podman compose up -d db
```

**Old CPU (the course server, Xeon E5-2609 v2, no AVX2):** the normal `lancedb` wheel is built for AVX2 and crashes there with
`Illegal instruction` (exit code 132, [lancedb#3324](https://github.com/lancedb/lancedb/issues/3324)). On x86-64 Linux `pyproject.toml`
therefore installs `lancedb-compat==0.42.1`, the same release built by the LanceDB maintainers for CPUs without AVX2 (same `lancedb` module; the 0.40.0 compat wheel cannot be imported, its version lookup fails).
Fallback if that wheel also fails: build LanceDB from source with `LANCEDB_FROM_SOURCE=1 podman compose build` (long build).
The image build ends with a check that `import lancedb` works on the CPU.

Optional environment: `DATA_HOST`, `DB_URI` (`./lancedb_data`; `/db` in the container), `RESULTS_DIR`, `SERVER_URL`, `LOAD_BATCH_ROWS` (`50000`),
`RANDOM_SEED` (`42`, only for spot checks).

### Datasets

| File | Content |
|---|---|
| `train.csv` | `id,"[v0,v1,...]"`, one vector per row, ids are 0-based row positions |
| `test.csv` | same format, the query vectors |
| `ground_truth.csv` | `query_id,rank,neighbor_id,distance`, the true neighbors of each query |
| `manifest.json` | row count, query count, dimension (only in our Hugging Face copy; used by `check_setup.py` and `ddl.py`) |
| `test_plan.txt`, `inputs/{vector,pair,set}.csv` | the shared test plan and query inputs of the course (when present) |

| Dataset | Train vectors | Dim | Queries | Neighbors per query | `train.csv` | Metric |
|---|---|---|---|---|---|---|
| `cohere-small-100k` (`cohere`) | 100,000 | 768 | 1,000 | 1000 | 0.96 GB | cosine |
| `nytimes-256-angular` (`nytimes`) | 290,000 | 256 | 10,000 | 1000 | 1.0 GB | cosine |
| `pubmed-arxiv` | 400,335 | 768 | 1,000 | 1000 | 4.2 GB | cosine |
| `glove-200-angular` (`glove`) | 1,183,514 | 200 | 10,000 | 100 | 3.0 GB | cosine |
| `ccnews-nomic-768-normalized` (`ccnews`) | 495,328 | 768 | 1,000 | 100 | 5.2 GB | cosine |

The metric is configured in `DATASETS` in `src/lancedb_bench/config.py` (the CSVs carry none); query 1 verifies it, because exact
search with a wrong metric does not reproduce the ground truth. **To add a dataset:** put its folder in `DATA_HOST`, add one line
(name, metric) to `DATASETS`, and use the new name.

## 5. Design and implementation

- `scripts/ddl.py`: part 1 creates the Arrow schema and an empty table; part 2 compacts the table after loading and checks that
  there is no index.
- `scripts/ingest.py`: streams `train.csv` with `pyarrow.csv.open_csv` in 50,000-row batches (never the whole file in RAM), checks that
  ids are row positions and the dimension is constant, then verifies the row count and a seeded random sample of vectors.
- `scripts/load.py`: the script behind `db load` (schema, ingest, compaction, then the loaded marker).
- `src/lancedb_bench/server.py`, `goals.py`: the wrapper and the exact implementation of queries 2-12.
- `src/lancedb_bench/spec.py`: the single definition of every query's parameters (types, validation, usage text).
- `src/lancedb_bench/client.py`, `cli.py`, `runner.py`, `measure.py`: the client, the CLI, the test cycle and the measurements.
- `scripts/check_setup.py`: checks the loaded table against the dataset files (row count, dimension, no index, ground truth).
- `scripts/test_goals.py`: end-to-end test on a tiny synthetic dataset (all queries against NumPy, error cases, `db test`).
- `scripts/make_query_inputs.py`: generates `queries/<dataset>/` (`inputs/{vector,set,pair}.csv` and `test_plan.txt`, the layout of `~/ADB/<dataset>/`).

`docs/how-it-works.md` walks through the code file by file.

## 6. Goals and queries

### The `db` command

| command | what it does |
|---|---|
| `db load <dataset>` | fills the single table `vectors` with the dataset's `train.csv` (`scripts/load.py` in the db container: schema, 50,000-row batches, compaction, no index). Replaces any other loaded dataset. Short names: `cohere`, `nytimes`, `ccnews`, `glove` (full names also work) |
| `db exec <query> <params...>` | runs the query on the data currently in the database (no dataset name) and prints the output |
| `db clean` | drops the table |
| `db test <dataset...\|all> [--plan FILE] [--keep]` | measured cycle: `load` -> every query of the dataset's `test_plan.txt` once (outputs not printed) -> `clean` (`--keep` skips it); prints a summary table and writes `results/test_<dataset>_<time>.csv` |

The test plan (`<dataset folder>/test_plan.txt`, shared by all groups) has one query per line, written as the parameters of `db exec`
(paths relative to the dataset folder, `#` starts a comment). Our generated plans are in `queries/<dataset>/test_plan.txt` (`--plan`).

Measures per step: **time** [ms] on the client clock around the query only (input files are read before the timer starts);
**CPU time** [ms] of the db container over all cores (cgroup `cpu.stat`; outside a container, the CPU time of the server process
tree); **cores** = CPU time / time; **RAM peak** [MB] of the db container (cgroup `memory.current` sampled every 50 ms); **throughput**
[1/s] = query vectors handled per second (Q1: all test vectors, a `set.csv` query: its 5 vectors, otherwise 1; load: rows per second).
Columns: `timestamp,dataset,step,query,params,time_ms,cpu_ms,cores,ram_peak_mb,throughput,status,result`. `result` says how much the query returned
(`22 vectors`, `counts 22,16,16,21,16; 91 vectors`, `5 stat lines`, or the `passed (...)` line of query 1) without storing the output, so you can check that the
parameters make sense (0 vectors or a huge count is a sign to change them). The measures are a first version and
may change after the next class meeting.

### Queries

The queries 1-12 are the agreed common list, with the same definitions as the other groups. **Input vectors** are text files, one vector
per line, comma-separated numbers (brackets, quotes, spaces and a trailing comma are tolerated; zero vectors are rejected). **Output
vectors** are the stored vectors, one per line, comma-separated float32 numbers, ordered by `(distance, id)`; notes go to stderr.
Distances are cosine distances (0..2), radii are inclusive, and the database is searched as is: a stored input vector is its own nearest
neighbor. Exit code: `0` success, `2` invalid parameters, `1` any other failure. The search inside the db container is:

```python
table.search(vec).distance_type(metric).bypass_vector_index().limit(k).select(["id", "_distance"])  # exact flat scan, no index
```

| Query | Command | Logic |
|---|---|---|
| 1 | `db exec 1 <test.csv> <ground_truth.csv>` | Ground truth check: every test vector is searched with k = neighbors per query in the ground truth (via `POST /search`) and compared with it. Prints `passed (...)`/`FAILED (...)` with exact matches, recall@k, ties (same distance as the k-th neighbor, ±1e-5), max distance error; exit code 1 on failure. Passes at recall@k >= 0.95 (the agreed threshold); exact search gives about 1.0. |
| 2 | `db exec 2 <vector_file> <k>` | kNN of one vector. |
| 3 | `db exec 3 <vectors_file> <k_list>` | kNN of each input vector in input order; `k_list` is one k per vector (`2,3`) or a single k for all. |
| 4 | `db exec 4 <vectors_file> <k>` | kNN of the set: distance to the set = distance to its nearest member; per-member top k, merged, best k kept. |
| 5 | `db exec 5 <vector_file> <distance>` | Sphere: all vectors with distance <= `distance` (exact `distance_range` scan; half-open upper bound nudged by 1e-6 and post-filtered). |
| 6 | `db exec 6 <vectors_file> <distance>` | Sphere per input vector: first line the counts, then the vectors of each sphere in input order. |
| 7 | `db exec 7 <vector_file> <r_min> <r_max>` | Donut: `r_min <= distance <= r_max`; `r_min > r_max` is an error. |
| 8 | `db exec 8 <vectors_file> <distance>` | Per input vector one line `mean,median,stdev,variance` of the distances inside its sphere (population statistics, `,,,` when empty). |
| 9 | `db exec 9 <vectors_file>` | Nearest neighbor of the midpoint `A/\|A\| + B/\|B\|` of exactly two vectors; opposite directions are an error. |
| 10 | `db exec 10 <begin> <end>` | The stored vectors with `begin <= id <= end`, ascending id. |
| 11 | `db exec 11 <k> <vector_file> <m>` | Reverse kNN: candidates are the m nearest vectors of V; x is a result when fewer than k other vectors are strictly closer to x than V. A larger m finds more. |
| 12 | `db exec 12 <vectors_file> <k>` | Outlier: the input vector with the largest distance to its k-th nearest neighbor (ties: first in file). |

Ready-made inputs and commands for every dataset are in `queries/` ([queries/README.md](queries/README.md)); `db help` prints the usage.

## 7. Roles

TBA

## 8. Results

No benchmark has been run with the current setup (no index, exact search, `db test` measures) yet. Results are added here after
a run on the course server, with the hardware, the Podman limits, the library versions and the warm/cold state recorded.
`results/test_<dataset>_<time>.csv` files are written by `db test`; commit only small summaries.

## 9. User manual and reproduction

```bash
export DATA_HOST=~/ADB COMPOSE_PROJECT_NAME=lancedb07
podman compose build
podman compose up -d db

# the agreed commands, as ./db from the repository folder (a wrapper around the client container;
# it starts the db container if needed and maps ~/ADB and ./queries paths into the container)
./db load cohere
./db exec 2 ~/ADB/cohere-small-100k/inputs/vector.csv 10
./db exec 1 ~/ADB/cohere-small-100k/test.csv ~/ADB/cohere-small-100k/ground_truth.csv
./db clean

# measured cycle: load -> test plan (default: ~/ADB/<dataset>/test_plan.txt) -> clean, results in results/test_<dataset>_<time>.csv
./db test cohere

# the same without the wrapper
podman compose run --rm benchmark db exec 2 queries/cohere-small-100k/inputs/vector.csv 10

# datasets that are not on disk yet (needs DATASET, e.g. cohere-small-100k or all)
DATASET=cohere-small-100k podman compose --profile download run --rm download

# setup check against the loaded table (row count, dimension, no index, ground truth), and cleanup
podman compose exec db python scripts/check_setup.py --dataset cohere --all-queries
scripts/clean.sh
```

Without containers (development), after `uv sync --extra db`:

```bash
uv run uvicorn lancedb_bench.server:app --port 8000          # terminal 1
uv run db load cohere                                        # terminal 2
uv run db exec 2 queries/cohere-small-100k/inputs/vector.csv 10
uv run python scripts/test_goals.py                          # end-to-end test on synthetic data
```

## 10. Self-evaluation

What works: all queries 1-12 run exactly (no index, flat scan) and are checked against NumPy in the end-to-end test; all datasets
stream-load in 50,000-row batches with low RAM; the `db` CLI, the test plan and the measures follow the class agreement.

Shortcomings:

- **Nothing has been measured on the course server yet**, so the results section is empty and the cgroup CPU/RAM measures and the
  Podman bind mounts are not verified there.
- **Speed:** every search scans the whole table; queries with many scans (Q3, Q4, Q12 per input vector, Q11 with m+1 scans) will be
  slow on the large datasets.
- **Measures:** the CPU and RAM figures come from the container's cgroup, which includes the page cache; the exact definition of the
  measures may still change after the class meeting.
- Insert and delete queries are not part of the agreed list and are not implemented.
