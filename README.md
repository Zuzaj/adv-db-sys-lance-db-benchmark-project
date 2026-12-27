# Advanced Database Systems 2026: LanceDB benchmark

Group 07: Zuzanna Jarlaczyńska, Tomasz Strycharz. Course: Advanced Database Systems 2026.

Vector-search benchmark of **LanceDB** (open-source, embedded) on four shared datasets (`cohere-small-100k`, `nytimes-256-angular`,
`glove-200-angular`, `ccnews-nomic-768-normalized`; `pubmed-arxiv` and `uform-wiki-1m` remain in `EXTRA_DATASETS` outside `all`).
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
 | cgroup CPU meter (measure.py)         | -----------> | times every step, no lancedb      |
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
`RANDOM_SEED` (`42`, only for spot checks), `MEASURE_RAM` (`0` by default; set `1` to enable optional 50 ms RAM sampling).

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
| `glove-200-angular` (`glove`) | 1,183,514 | 200 | 10,000 | 100 | 3.0 GB | cosine |
| `ccnews-nomic-768-normalized` (`ccnews`) | 495,328 | 768 | 1,000 | 100 | 5.2 GB | cosine |

The metric is configured in `DATASETS` in `src/lancedb_bench/config.py` (the CSVs carry none); query 1 verifies it, because exact
search with a wrong metric does not reproduce the ground truth. **To add a dataset:** put its folder in `DATA_HOST`, add one line
(name, metric) to `DATASETS`, and use the new name.

## 5. Design and implementation

### Schema (DDL as code in `scripts/ddl.py`)

Every dataset is loaded into the single table `vectors` with two columns:

| Column | Type | Meaning |
|---|---|---|
| `id` | `int64` | 0-based row position in `train.csv`; matches IDs in `ground_truth.csv` |
| `vector` | `fixed_size_list<float32>[d]` | Float32 embedding, with dimension `d` taken from the dataset |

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
| `db test <dataset...\|all> [--plan FILE] [--keep] [--skip-q1] [--queries 2,4,8,11] [--tag NAME]` | measured cycle: `load` -> selected queries of `test_plan.txt` once (outputs not printed; `--queries` filters query numbers, `--skip-q1` skips Q1) -> `clean` (`--keep` skips it); prints a summary table and writes `results/test_<dataset>_<profile>_<time>.csv` |

The test plan (`<dataset folder>/test_plan.txt`, shared by all groups) has one query per line, written as the parameters of `db exec`
(paths relative to the dataset folder, `#` starts a comment). Our generated plans are in `queries/<dataset>/test_plan.txt` (`--plan`).

Measures per step:
- **Latency (`time_ms`)**: wall-clock ms on the client clock around the step only (input files are read before the timer starts; one run per step). Includes the HTTP round-trip (`httpx` to FastAPI over Podman loopback), request/response serialization (raw float32 bytes for Q1 `POST /search`, JSON for Q2–Q12), and formatting of returned vectors (~1 ms overhead).
- **CPU time (`cpu_ms`)**: CPU time of the db container summed over all cores from cgroup `cpu.stat` (`usage_usec` delta, same unit as latency; outside a cgroup, process tree CPU time).
- **Cores (`cores`)**: derived `cpu_ms / time_ms` (average busy cores).
- **Disk size (`disk_mb`)**: live size of the LanceDB folder (`DB_URI`) after `load` (`optimize(cleanup_older_than=0)`) and again at the very end right before `clean` (empty on `exec` rows).
- **Throughput (`throughput`)**: bulk steps only — `load` (`rows / s`) and `Q1` (`test vectors / s`), left empty for single queries (`Q2–Q12`) and `clean`.
- **Optional RAM (`ram_peak_mb`)**: disabled by default (`MEASURE_RAM=0`) as agreed in the updated baseline; set `MEASURE_RAM=1` in the db container to re-enable 50 ms cgroup/process sampling.

Columns: `timestamp,profile,dataset,step,query,params,time_ms,cpu_ms,cores,disk_mb,throughput,status,result` (plus `ram_peak_mb` only when `MEASURE_RAM=1`). `profile` is auto-detected from the db container's cgroup limits (`unrestricted` or e.g. `1cpu_2gb`, overridable via `--tag`). `result` summarizes what came back (`50 vectors`, `counts ...`, `5 stat lines`, or Q1's `passed (...)` line) without storing the output.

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

**Environment & conditions (course server runs, Dec 14–15, 2026):** Intel Xeon E5-2609 v2 (Ivy Bridge, no AVX/AVX2/FMA), 64 GB RAM,
rootless Podman (no CPU/memory limits), `lancedb-compat==0.42.1`, `pyarrow==26.0.0`, Python 3.12, exact flat scan (no index), **warm cache**
(`load` runs immediately before the queries), one run per step. Full CSVs are in `results/test_<dataset>_*.csv`.

*(Note: these runs were captured just before `disk_mb` replaced `ram_peak_mb` and `throughput` was restricted to bulk steps; re-running `db test` with `--skip-q1` on the updated code will record `disk_mb` directly in the CSV.)*

### Highlighted comparison queries (`load`, `Q2`, `Q4`, `Q5`, `Q8`, `Q11`)

Latency `time_ms` (and DB container `cpu_ms` / `cores`):

| Step | `cohere-small-100k` | `nytimes-256-angular` | `glove-200-angular` | `ccnews-nomic-768-normalized` |
|---|---|---|---|---|
| `load` (rows/s) | 27,126 ms (3,686.5/s) | 27,304 ms (10,621.3/s) | 76,866 ms (15,397.2/s) | 130,796 ms (3,787.0/s) |
| `Q2` (kNN, k=10) | 354.8 ms (827.3 cpu, 2.33c) | 418.3 ms (744.1 cpu, 1.78c) | 1,050.4 ms (2,184.1 cpu, 2.08c) | 1,347.5 ms (3,882.1 cpu, 2.88c) |
| `Q4` (set kNN, k=20) | 1,534.3 ms (3,891.2 cpu, 2.54c) | 1,871.7 ms (3,623.2 cpu, 1.94c) | 5,388.1 ms (11,221.1 cpu, 2.08c) | 6,183.7 ms (18,177.9 cpu, 2.94c) |
| `Q5` (sphere) | 380.9 ms (812.3 cpu, 2.13c) | 435.2 ms (969.4 cpu, 2.23c) | 1,130.7 ms (2,271.6 cpu, 2.01c) | 1,224.4 ms (3,491.9 cpu, 2.85c) |
| `Q8` (batch stats) | 1,471.6 ms (3,462.8 cpu, 2.35c) | 1,927.0 ms (3,719.5 cpu, 1.93c) | 5,364.8 ms (11,237.9 cpu, 2.09c) | 6,271.4 ms (18,250.6 cpu, 2.91c) |
| `Q11` (reverse kNN) | 65,703.6 ms (154,298 cpu, 2.35c) | 75,975.7 ms (148,566 cpu, 1.96c) | 214,959.6 ms (450,726 cpu, 2.10c) | 248,821.6 ms (735,564 cpu, 2.96c) |

### Query 1 correctness gate (full test set, exact search)

| Dataset | Test queries | Exact matches | Recall@k | Ties | Max dist err | Time | Throughput |
|---|---|---|---|---|---|---|---|
| `cohere-small-100k` | 1,000 | 1,000 / 1,000 | 0.999998 (k=1000) | 2 | 6.7e-07 | 326.3 s | 3.1 q/s |
| `nytimes-256-angular` | 10,000 (9 undef.) | 9,991 / 9,991 | 0.999865 (k=1000) | 1,345 | 8.9e-07 | 4,247.6 s | 2.4 q/s |
| `glove-200-angular` | 10,000 | 10,000 / 10,000 | 0.999999 (k=100) | 1 | 3.3e-07 | 10,717.6 s | 0.9 q/s |
| `ccnews-nomic-768-normalized` | 1,000 | 1,000 / 1,000 | 0.999970 (k=100) | 3 | 3.6e-07 | 1,247.1 s | 0.8 q/s |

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

# Test Set 1 (unrestricted): full 12-query cycle -> results/test_<dataset>_unrestricted_<time>.csv
./db test all

# Test Set 2 (1 core, 2 GB RAM via compose.limited.yaml): selected performance queries -> results/test_<dataset>_1cpu_2gb_<time>.csv
podman compose down
LIMITED=1 ./db test all --queries 2,4,8,11
# Override limits or batch size at runtime if needed (e.g. if ccnews hits OOM):
# LOAD_BATCH_ROWS=5000 LIMITED=1 ./db test ccnews --queries 2,4,8,11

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
uv run --extra db python scripts/test_goals.py               # end-to-end test on synthetic data
```

## 10. Self-evaluation

What works: all queries 1–12 run exactly (no index, flat scan) across all four shared datasets on the course server with `lancedb-compat==0.42.1`,
passing the Query 1 ground-truth gate (`recall >= 0.999865`, `max_dist_err <= 8.9e-7`); `scripts/test_goals.py` verifies all queries against NumPy;
all datasets stream-load in 50,000-row batches; and `db test` reports client latency, cgroup CPU time, busy cores, live disk size, and bulk throughput.

Shortcomings:

- **Speed without AVX2 / without an index:** every search scans the whole table, and the course server's Ivy Bridge CPU lacks AVX/AVX2/FMA
  (forcing `lancedb-compat==0.42.1`). Multi-scan queries (Q3, Q4, Q8, Q12) and especially Q11 (201 scans) and Q1 (10,000 scans on `glove`: ~3 hours)
  are slow.
- **Fresh `disk_mb` run pending:** the committed Dec 14–15 server CSVs predate adding `disk_mb` and dropping default RAM sampling; a quick re-run
  with `./db test <dataset> --skip-q1` on the server will record `disk_mb` in the new CSV schema.
- **Warm cache & single runs:** `db test` runs once per step immediately after `load` (warm OS page cache); cold-cache runs and multi-run variance
  were not measured.
- Insert and delete queries are not part of the agreed list and are not implemented.
