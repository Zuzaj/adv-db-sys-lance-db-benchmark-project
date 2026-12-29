# Advanced Database Systems 2026: LanceDB benchmark

Group 07: Zuzanna Jarlaczyńska, Tomasz Strycharz. Course: Advanced Database Systems 2026.

Vector-search benchmark of **LanceDB** (open-source, embedded) on four shared datasets (`cohere-small-100k`, `nytimes-256-angular`,
`glove-200-angular`, `ccnews-nomic-768-normalized`; `pubmed-arxiv` and `uform-wiki-1m` remain in `EXTRA_DATASETS` outside `all`).
The database runs in its own container behind a stateless HTTP wrapper, and a separate client container runs the agreed
`db load | exec | clean | test` commands, as agreed in class for all databases, embedded ones included. Containers are run with **Podman**.

## 1. Choice of technology

LanceDB is an embedded vector database built on the Lance columnar format and Apache Arrow (pinned `0.42.1`). It runs inside the
calling process and keeps its tables in a local directory, like SQLite or DuckDB, so there is no database server to install.
Because standard `lancedb` wheels are compiled with `target-cpu=haswell` (AVX2/FMA/F16C) and crash with `SIGILL` ([lancedb#3324](https://github.com/lancedb/lancedb/issues/3324))
on the course server's older Ivy Bridge CPU (Intel Xeon E5-2609 v2, `sse4_2` only), x86-64 Linux builds pin the official pre-Haswell
compatibility wheel **`lancedb-compat==0.42.1`** (identical API and module, without AVX2 acceleration).

- The schema is defined in code (an Arrow schema) instead of SQL `CREATE TABLE`: `id: int64`, `vector: fixed_size_list<float32>[dim]`.
- **No index is created.** The agreed rule is: if the technology can run queries without an index, run all of them without one.
  LanceDB searches an unindexed table by an exact flat scan, so every result is exact (recall 1.0) and the latencies of all
  groups are comparable at the same accuracy. The price is speed: one search scans the whole table (about 0.9–1.0 s on glove-200 without AVX2).
- A database is a folder (`DB_URI`); each table is a subfolder `<name>.lance/` with `data/` (immutable Lance fragment files),
  `_versions/` (one manifest per table version) and `_transactions/`. Every write creates a new version and old files stay on disk
  until `optimize(cleanup_older_than=0)`, which `db load` runs, so the folder holds only the live data.
- All datasets use the one table `vectors`, loaded one at a time. The loaded dataset is recorded in `<DB_URI>/loaded_dataset.txt`;
  the distance metric of each dataset (cosine for all) is configured in `src/lancedb_bench/config.py`.

## 2. Architecture

```
 db container                                          benchmark container (client)
 +---------------------------------------+  HTTP :8000  +----------------------------------------+
 | /data: datasets (read-only)           | <----------- | db load | exec | clean | test          |
 | /db: LanceDB directory                |  /load /clean| /data:ro   datasets, test plans        |
 | Stateless FastAPI wrapper (server.py) |  /goal/{n}   | /workspace/queries:ro  inputs          |
 | embedded LanceDB, no index            |  /search     | /results: test_<ds>_<profile>_<t>.csv  |
 | cgroup CPU meter (measure.py)         | -----------> | times every step, no lancedb           |
 +---------------------------------------+              +----------------------------------------+
```

- The **db container** (`compose.yaml`, service `db`) holds the embedded database and exposes `/load` (runs `scripts/load.py`),
  `/clean`, `/goal/{n}` (queries 2-12), `/search` (one kNN search, used by query 1), `/measure/start|stop` and `/health`.
- The **benchmark container** (service `benchmark`) has no database engine. It reads the input files and the test plan, sends the
  vectors to the wrapper over HTTP, times every step on its own clock, and writes the results CSV.
- Two resource profiles are supported:
  - **Test Set 1 (`compose.yaml`, unrestricted):** no CPU or memory limits on `db` (62 GiB RAM, 16 vCPUs on the course server).
  - **Test Set 2 (`compose.limited.yaml`, `LIMITED=1`):** caps `db` to 1 CPU core and 2 GiB RAM. Because rootless Podman on the course server delegates cgroup v2 `[memory pids]` only (no `cpu`/`cpuset` controller), RAM is enforced via Podman's `mem_limit: 2g` while CPU is pinned via `taskset -c 0` (inherited by all LanceDB threads and `load.py` subprocesses). `LOAD_BATCH_ROWS` defaults to `10000` in this profile to avoid swap spilling during `ccnews` ingest.

## 3. Prerequisites

- Linux with **Podman** and `podman compose` (the course server has them). macOS works too, with a running Podman machine.
- Natively, without containers (development only): Python 3.12 and [`uv`](https://docs.astral.sh/uv/).
- The datasets, as `<dataset>/{train.csv, test.csv, ground_truth.csv}`: on the course server they are in `~/ADB`; elsewhere
  `scripts/download.py` fetches them from the Hugging Face repo `zuzaj/ADB` (the four shared baseline `train.csv` files are about 10.2 GB, plus smaller `test.csv` and `ground_truth.csv` splits).
  Disk for the database: roughly the raw float32 size of one dataset (the table is replaced on every `db load`).

## 4. Installation and setup

```bash
git clone ssh://git@gitlab.kis.agh.edu.pl:2222/ads-2026/07-tomasz-strycharz-zuzanna-jarlaczynska.git
cd 07-tomasz-strycharz-zuzanna-jarlaczynska
export DATA_HOST=~/ADB                       # the folder with the datasets (default: ./data)
export COMPOSE_PROJECT_NAME=lancedb07        # on the shared server: your own project name
podman compose -p lancedb07 build
podman compose -p lancedb07 up -d db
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
| `cohere-small-100k` (`cohere`) | 100 000 | 768 | 1 000 | 1 000 | 0.96 GB | cosine |
| `nytimes-256-angular` (`nytimes`) | 290 000 | 256 | 10 000 | 1 000 | 1.0 GB | cosine |
| `glove-200-angular` (`glove`) | 1 183 514 | 200 | 10 000 | 100 | 3.0 GB | cosine |
| `ccnews-nomic-768-normalized` (`ccnews`) | 495 328 | 768 | 1 000 | 100 | 5.2 GB | cosine |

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
- `scripts/ingest.py`: streams `train.csv` with `pyarrow.csv.open_csv` in 50 000-row batches (never the whole file in RAM), checks that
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
| `db load <dataset>` | fills the single table `vectors` with the dataset's `train.csv` (`scripts/load.py` in the db container: schema, 50 000-row batches, compaction, no index). Replaces any other loaded dataset. Short names: `cohere`, `nytimes`, `ccnews`, `glove` (full names also work) |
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

### 8.1 Environment and test profiles

All measurements were executed on the shared course benchmark server (`isi2adb`):

- **Hardware & OS:** Intel Xeon E5-2609 v2 @ 2.50 GHz (Ivy Bridge, 16 vCPUs, SIMD flags up to `sse4_2` — **no AVX/AVX2/FMA**), 62 GiB RAM, Rocky Linux, rootless Podman with cgroup v2 (`systemd`, delegated controllers `[memory pids]`).
- **Software & AVX2 compatibility:** **`lancedb-compat==0.42.1`** (pinned on x86-64 Linux because standard `lancedb` wheels require AVX2 and fail with `SIGILL` on Xeon E5-2609 v2, [lancedb#3324](https://github.com/lancedb/lancedb/issues/3324); exact flat scans therefore run without AVX2/FMA SIMD acceleration), `pyarrow==26.0.0`, Python 3.12, exact flat scan (no vector or scalar index), **warm OS page cache** (`load` runs immediately before queries in each `db test` cycle), one run per step, RAM sampling disabled (`MEASURE_RAM=0`).
- **Measured query set:** `load`, Query 1 (ground-truth correctness gate), the four agreed performance queries (`Q2` k=10, `Q4` k=20, `Q8` 5-vector batch range stats, `Q11` reverse kNN), and `clean` (with live `disk_mb` recorded after `load` and again right before `clean`).

| Profile | Dates (UTC) | CPU limit | RAM limit | `LOAD_BATCH_ROWS` | Total wall time (4 datasets) | CSVs |
| --- | --- | --- | --- | ---: | ---: | --- |
| **Test Set 1 (`unrestricted`)** | 2026-12-28 | Unrestricted (16 host vCPUs) | Unrestricted (62 GiB host) | 50 000 | 4h 25m | `results/test_*_unrestricted_*.csv` |
| **Test Set 2 (`1cpu_2gb`)** | 2026-12-28 – 29 | 1 core (`taskset -c 0`) | 2 GiB (`mem_limit: 2g`) | 10 000 | 11h 44m | `results/test_*_1cpu_2gb_*.csv` |

**Why Test Set 2 uses `taskset -c 0` and `LOAD_BATCH_ROWS=10000`:**
1. **CPU capping without rootless `cpu` cgroup:** On `isi2adb`, rootless Podman delegates `[memory pids]` only (no `cpu`/`cpuset` controller), so standard Compose `cpus` limits are unsupported. `compose.limited.yaml` caps RAM via Podman's cgroup (`mem_limit: 2g`, verified `/sys/fs/cgroup/memory.max = 2147483648`) and pins the database server to core 0 via `taskset -c 0` (inherited by all LanceDB threads and `load.py` subprocesses, verified `os.sched_getaffinity(1) == {0}`). Note that the server's `podman-compose` ignores `memswap_limit` and keeps Podman's default 2 GiB swap allowance.
2. **Ingest batch size under 2 GiB RAM:** Smoke-testing `ccnews` (5.2 GB CSV, 768-dim) with `LOAD_BATCH_ROWS=50000` under `mem_limit: 2g` hit the 2 GiB ceiling and spilled **1.09 GiB** (`1 169 035 264 B`) into swap. Lowering to `LOAD_BATCH_ROWS=10000` (the default in `compose.limited.yaml`) reduced peak swap to **1.96 MiB** (`2 056 192 B`, 568× lower) with zero OOMs. Because `load` finishes with `table.optimize(cleanup_older_than=0)`, the resulting compacted table on disk — and therefore `disk_mb` and every query `Q1–Q11` — is identical.

### 8.2 Disk usage (`disk_mb`)

Measured as the live size of `DB_URI` (`vectors.lance/` + `loaded_dataset.txt`) in binary MiB (`bytes / 1024²`) right after `load` (`optimize(cleanup_older_than=0)`) and again at the very end right before `clean`.

| Dataset | Vectors | Dim | Raw float32 payload | Post-`load` `disk_mb` (Set 1 / Set 2) | Pre-`clean` `disk_mb` (Set 1 / Set 2) | Overhead vs. raw float32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cohere-small-100k` | 100 000 | 768 | 292.97 MiB | 293.16 / 293.16 MiB | 293.16 / 293.16 MiB | +0.06% |
| `nytimes-256-angular` | 290 000 | 256 | 283.20 MiB | 283.81 / 283.81 MiB | 283.81 / 283.81 MiB | +0.22% |
| `glove-200-angular` | 1 183 514 | 200 | 902.95 MiB | 905.69 / 905.70 MiB | 905.69 / 905.70 MiB | +0.30% |
| `ccnews-nomic-768-normalized` | 495 328 | 768 | 1 451.16 MiB | 1 452.23 / 1 452.23 MiB | 1 452.23 / 1 452.23 MiB | +0.07% |

Disk usage never grew during read-only query execution (`0.00 MiB` delta between post-`load` and pre-`clean`) and remained identical across both profiles.

### 8.3 Test Set 1 (`unrestricted`)

All 28 measured steps across the 4 datasets completed with `status=ok`. Latency (`time_ms`) and container CPU time (`cpu_ms`, summed across cores from cgroup `cpu.stat`) are in milliseconds; `cores = cpu_ms / time_ms`.

#### `cohere-small-100k` (100 000 × 768)

| Step | Params | `time_ms` | `cpu_ms` | `cores` | `disk_mb` | `throughput` | Outcome |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `load` | `train.csv` | 27 646.6 | 30 450.1 | 1.10 | 293.16 | 3 617.1 rows/s | `ok` |
| `Q1` | `test.csv ground_truth.csv` | 320 966.4 | 757 668.8 | 2.36 | — | 3.1 q/s | `1 000 / 1 000` exact |
| `Q2` | `inputs/vector.csv 10` | 321.3 | 709.2 | 2.21 | — | — | 10 vectors |
| `Q4` | `inputs/set.csv 20` | 1 549.1 | 3 959.5 | 2.56 | — | — | 20 vectors |
| `Q8` | `inputs/set.csv 0.235341` | 1 552.2 | 3 658.4 | 2.36 | — | — | 5 stat lines |
| `Q11` | `2000 inputs/vector.csv 200` | 65 283.2 | 155 665.8 | 2.38 | — | — | 6 vectors |
| `clean` | — | 44.5 | 44.0 | 0.99 | 293.16 | — | `ok` |

#### `nytimes-256-angular` (290 000 × 256)

| Step | Params | `time_ms` | `cpu_ms` | `cores` | `disk_mb` | `throughput` | Outcome |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `load` | `train.csv` | 26 494.5 | 29 769.8 | 1.12 | 283.81 | 10 945.7 rows/s | `ok` |
| `Q1` | `test.csv ground_truth.csv` | 4 295 688.2 | 7 843 012.9 | 1.83 | — | 2.3 q/s | `9 991 / 9 991` exact (9 undef.) |
| `Q2` | `inputs/vector.csv 10` | 404.2 | 772.6 | 1.91 | — | — | 10 vectors |
| `Q4` | `inputs/set.csv 20` | 2 044.4 | 3 965.4 | 1.94 | — | — | 20 vectors |
| `Q8` | `inputs/set.csv 0.754244` | 1 986.8 | 3 822.4 | 1.92 | — | — | 5 stat lines |
| `Q11` | `100 inputs/vector.csv 200` | 80 453.1 | 153 009.1 | 1.90 | — | — | 42 vectors |
| `clean` | — | 44.4 | 82.9 | 1.87 | 283.81 | — | `ok` |

#### `glove-200-angular` (1 183 514 × 200)

| Step | Params | `time_ms` | `cpu_ms` | `cores` | `disk_mb` | `throughput` | Outcome |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `load` | `train.csv` | 76 875.8 | 83 325.9 | 1.08 | 905.69 | 15 395.2 rows/s | `ok` |
| `Q1` | `test.csv ground_truth.csv` | 9 225 685.5 | 20 757 800.8 | 2.25 | — | 1.1 q/s | `10 000 / 10 000` exact |
| `Q2` | `inputs/vector.csv 10` | 936.8 | 2 032.2 | 2.17 | — | — | 10 vectors |
| `Q4` | `inputs/set.csv 20` | 4 838.6 | 10 671.9 | 2.21 | — | — | 20 vectors |
| `Q8` | `inputs/set.csv 0.650985` | 4 554.0 | 10 405.9 | 2.28 | — | — | 5 stat lines |
| `Q11` | `100 inputs/vector.csv 200` | 181 666.1 | 415 602.0 | 2.29 | — | — | 16 vectors |
| `clean` | — | 128.3 | 125.5 | 0.98 | 905.69 | — | `ok` |

#### `ccnews-nomic-768-normalized` (495 328 × 768)

| Step | Params | `time_ms` | `cpu_ms` | `cores` | `disk_mb` | `throughput` | Outcome |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `load` | `train.csv` | 127 529.6 | 138 808.8 | 1.09 | 1 452.23 | 3 884.0 rows/s | `ok` |
| `Q1` | `test.csv ground_truth.csv` | 1 202 470.1 | 3 597 895.8 | 2.99 | — | 0.8316 q/s | `1 000 / 1 000` exact |
| `Q2` | `inputs/vector.csv 10` | 1 234.2 | 3 629.1 | 2.94 | — | — | 10 vectors |
| `Q4` | `inputs/set.csv 20` | 5 940.3 | 17 839.1 | 3.00 | — | — | 20 vectors |
| `Q8` | `inputs/set.csv 0.25719` | 5 999.3 | 18 057.1 | 3.01 | — | — | 5 stat lines |
| `Q11` | `100 inputs/vector.csv 200` | 242 901.9 | 726 153.5 | 2.99 | — | — | 10 vectors |
| `clean` | — | 177.2 | 175.4 | 0.99 | 1 452.23 | — | `ok` |

### 8.4 Test Set 2 (`1cpu_2gb`)

All 28 measured steps across the 4 datasets completed with `status=ok` under `taskset -c 0`, `mem_limit: 2g`, and `LOAD_BATCH_ROWS=10000`.

#### `cohere-small-100k` (100 000 × 768)

| Step | Params | `time_ms` | `cpu_ms` | `cores` | `disk_mb` | `throughput` | Outcome |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `load` | `train.csv` | 25 219.8 | 25 686.0 | 1.02 | 293.16 | 3 965.1 rows/s | `ok` |
| `Q1` | `test.csv ground_truth.csv` | 645 778.8 | 654 522.7 | 1.01 | — | 1.5 q/s | `1 000 / 1 000` exact |
| `Q2` | `inputs/vector.csv 10` | 627.8 | 619.5 | 0.99 | — | — | 10 vectors |
| `Q4` | `inputs/set.csv 20` | 3 057.9 | 3 019.8 | 0.99 | — | — | 20 vectors |
| `Q8` | `inputs/set.csv 0.235341` | 2 986.1 | 3 124.8 | 1.05 | — | — | 5 stat lines |
| `Q11` | `2000 inputs/vector.csv 200` | 130 473.1 | 133 026.1 | 1.02 | — | — | 6 vectors |
| `clean` | — | 51.7 | 50.3 | 0.97 | 293.16 | — | `ok` |

#### `nytimes-256-angular` (290 000 × 256)

| Step | Params | `time_ms` | `cpu_ms` | `cores` | `disk_mb` | `throughput` | Outcome |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `load` | `train.csv` | 26 859.0 | 27 250.7 | 1.01 | 283.81 | 10 797.1 rows/s | `ok` |
| `Q1` | `test.csv ground_truth.csv` | 6 043 854.0 | 6 059 587.8 | 1.00 | — | 1.7 q/s | `9 991 / 9 991` exact (9 undef.) |
| `Q2` | `inputs/vector.csv 10` | 592.6 | 584.7 | 0.99 | — | — | 10 vectors |
| `Q4` | `inputs/set.csv 20` | 2 765.7 | 2 729.7 | 0.99 | — | — | 20 vectors |
| `Q8` | `inputs/set.csv 0.754244` | 2 719.0 | 2 864.9 | 1.05 | — | — | 5 stat lines |
| `Q11` | `100 inputs/vector.csv 200` | 115 082.2 | 117 114.7 | 1.02 | — | — | 42 vectors |
| `clean` | — | 48.4 | 47.4 | 0.98 | 283.81 | — | `ok` |

#### `glove-200-angular` (1 183 514 × 200)

| Step | Params | `time_ms` | `cpu_ms` | `cores` | `disk_mb` | `throughput` | Outcome |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `load` | `train.csv` | 78 534.3 | 79 930.0 | 1.02 | 905.70 | 15 070.0 rows/s | `ok` |
| `Q1` | `test.csv ground_truth.csv` | 11 515 505.8 | 11 570 120.8 | 1.00 | — | 0.8684 q/s | `10 000 / 10 000` exact |
| `Q2` | `inputs/vector.csv 10` | 1 528.4 | 1 097.1 | 0.72 | — | — | 10 vectors |
| `Q4` | `inputs/set.csv 20` | 6 708.3 | 5 946.0 | 0.89 | — | — | 20 vectors |
| `Q8` | `inputs/set.csv 0.650985` | 5 819.9 | 5 765.6 | 0.99 | — | — | 5 stat lines |
| `Q11` | `100 inputs/vector.csv 200` | 232 346.5 | 236 461.5 | 1.02 | — | — | 16 vectors |
| `clean` | — | 341.0 | 131.2 | 0.38 | 905.70 | — | `ok` |

#### `ccnews-nomic-768-normalized` (495 328 × 768)

| Step | Params | `time_ms` | `cpu_ms` | `cores` | `disk_mb` | `throughput` | Outcome |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `load` | `train.csv` | 114 445.3 | 116 712.3 | 1.02 | 1 452.23 | 4 328.1 rows/s | `ok` |
| `Q1` | `test.csv ground_truth.csv` | 17 194 910.0 | 4 470 038.5 | 0.26 | — | 0.0582 q/s | `1 000 / 1 000` exact |
| `Q2` | `inputs/vector.csv 10` | 25 113.9 | 4 888.6 | 0.19 | — | — | 10 vectors |
| `Q4` | `inputs/set.csv 20` | 81 627.4 | 23 251.3 | 0.28 | — | — | 20 vectors |
| `Q8` | `inputs/set.csv 0.25719` | 81 608.9 | 22 899.9 | 0.28 | — | — | 5 stat lines |
| `Q11` | `100 inputs/vector.csv 200` | 5 915 009.9 | 1 038 876.8 | 0.18 | — | — | 10 vectors |
| `clean` | — | 202.0 | 198.1 | 0.98 | 1 452.23 | — | `ok` |

#### Query 1 correctness gate summary (exact search, Set 1 & Set 2)

| Dataset | Test queries | Exact matches | Recall@k | Ties | Max dist err |
| --- | ---: | ---: | --- | ---: | ---: |
| `cohere-small-100k` | 1 000 | 1 000 / 1 000 | 0.999998 / 0.999997 (`k=1000`) | 2 / 3 | `6.7e-07` |
| `nytimes-256-angular` | 10 000 (9 undef.) | 9 991 / 9 991 | 0.999865 (`k=1000`) | 1 345 | `8.9e-07` |
| `glove-200-angular` | 10 000 | 10 000 / 10 000 | 0.999999 (`k=100`) | 1 | `3.3e-07` |
| `ccnews-nomic-768-normalized` | 1 000 | 1 000 / 1 000 | 0.999960 (`k=100`) | 4 | `3.6e-07` |

*(The 9 `undefined` queries on `nytimes` are zero vectors whose cosine distance is undefined in `ground_truth.csv`. The 1-tie difference on `cohere` between Set 1 and Set 2 is a single exact distance tie at the `k=1000` boundary out of 1 000 000 slots; both match 1 000 / 1 000 queries within `6.7e-07`.)*

### 8.5 Comparison: Test Set 2 (`1cpu_2gb`) vs. Test Set 1 (`unrestricted`)

Each cell shows **wall-time ratio** (`Set 2 / Set 1`), **total CPU delta** (`%`), and busy cores (`Set 1 → Set 2`).

| Step | `cohere-small-100k` | `nytimes-256-angular` | `glove-200-angular` | `ccnews-nomic-768-normalized` |
| --- | --- | --- | --- | --- |
| `load` | **0.91×** (`-15.6%` CPU, `1.10→1.02c`) | **1.01×** (`-8.5%` CPU, `1.12→1.01c`) | **1.02×** (`-4.1%` CPU, `1.08→1.02c`) | **0.90×** (`-15.9%` CPU, `1.09→1.02c`) |
| `Q1` | **2.01×** (`-13.6%` CPU, `2.36→1.01c`) | **1.41×** (`-22.7%` CPU, `1.83→1.00c`) | **1.25×** (`-44.3%` CPU, `2.25→1.00c`) | **14.30×** (`+24.2%` CPU, `2.99→0.26c`) |
| `Q2` | **1.95×** (`-12.6%` CPU, `2.21→0.99c`) | **1.47×** (`-24.3%` CPU, `1.91→0.99c`) | **1.63×** (`-46.0%` CPU, `2.17→0.72c`) | **20.35×** (`+34.7%` CPU, `2.94→0.19c`) |
| `Q4` | **1.97×** (`-23.7%` CPU, `2.56→0.99c`) | **1.35×** (`-31.2%` CPU, `1.94→0.99c`) | **1.39×** (`-44.3%` CPU, `2.21→0.89c`) | **13.74×** (`+30.3%` CPU, `3.00→0.28c`) |
| `Q8` | **1.92×** (`-14.6%` CPU, `2.36→1.05c`) | **1.37×** (`-25.0%` CPU, `1.92→1.05c`) | **1.28×** (`-44.6%` CPU, `2.28→0.99c`) | **13.60×** (`+26.8%` CPU, `3.01→0.28c`) |
| `Q11` | **2.00×** (`-14.5%` CPU, `2.38→1.02c`) | **1.43×** (`-23.5%` CPU, `1.90→1.02c`) | **1.28×** (`-43.1%` CPU, `2.29→1.02c`) | **24.35×** (`+43.1%` CPU, `2.99→0.18c`) |
| **Total wall** | `7.0 → 13.5 min` (**1.94×**) | `73.5 → 103.2 min` (**1.40×**) | `158.2 → 197.3 min` (**1.25×**) | `26.4 → 390.2 min` (**14.76×**) |

### 8.6 Remaining queries baseline (`Q3, Q5, Q6, Q7, Q9, Q10, Q12`, unrestricted)

The remaining 7 queries from the common 12-query specification (outside the 5-query performance benchmark) were executed end-to-end on the same server and `lancedb-compat==0.42.1` in the earlier unrestricted full-suite sweep (Dec 14–15, 2026; archived in `results/initial_runs/`). Each cell shows wall latency `time_ms` (`cpu_ms`, `cores`) and returned outcome.

| Query | `cohere-small-100k` | `nytimes-256-angular` | `glove-200-angular` | `ccnews-nomic-768-normalized` |
| --- | --- | --- | --- | --- |
| `Q3` (batch kNN, k=10) | 1 564.8 ms (3 631.0, 2.32c) — 50 vecs | 1 904.0 ms (3 681.8, 1.93c) — 50 vecs | 5 416.4 ms (11 313.4, 2.09c) — 50 vecs | 6 445.0 ms (18 523.6, 2.87c) — 50 vecs |
| `Q5` (sphere) | 380.9 ms (812.3, 2.13c) — 50 vecs | 435.2 ms (969.4, 2.23c) — 50 vecs | 1 130.7 ms (2 271.6, 2.01c) — 50 vecs | 1 224.4 ms (3 491.9, 2.85c) — 50 vecs |
| `Q6` (batch sphere) | 1 781.1 ms (3 789.8, 2.13c) — `28,92,93,12,95` (320) | 1 992.4 ms (3 777.4, 1.90c) — `23,72,37,78,91` (301) | 5 504.2 ms (11 389.6, 2.07c) — `27,42,91,62,43` (265) | 6 828.8 ms (19 065.4, 2.79c) — `78,44,19,85,90` (316) |
| `Q7` (donut) | 337.5 ms (791.6, 2.35c) — 41 vecs | 408.5 ms (781.1, 1.91c) — 40 vecs | 1 129.1 ms (2 291.6, 2.03c) — 40 vecs | 1 189.1 ms (3 564.0, 3.00c) — 40 vecs |
| `Q9` (midpoint) | 300.8 ms (713.3, 2.37c) — 1 vec | 380.4 ms (744.8, 1.96c) — 1 vec | 1 104.0 ms (2 280.5, 2.07c) — 1 vec | 1 215.2 ms (3 740.8, 3.08c) — 1 vec |
| `Q10` (id range 100..109) | 19.1 ms (19.9, 1.04c) — 10 vecs | 11.8 ms (12.7, 1.07c) — 10 vecs | 14.6 ms (17.1, 1.17c) — 10 vecs | 20.5 ms (20.9, 1.02c) — 10 vecs |
| `Q12` (outlier) | 1 533.4 ms (3 731.7, 2.43c) — 1 vec | 1 858.8 ms (3 603.4, 1.94c) — 1 vec | 5 344.4 ms (11 206.1, 2.10c) — 1 vec | 6 376.3 ms (18 381.1, 2.88c) — 1 vec |

### 8.7 Key observations

1. **The 2 GiB RAM page-cache cliff on `ccnews` (`13.6×–24.4×` slowdown):** `cohere` (293 MB), `nytimes` (284 MB), and `glove` (906 MB) fit inside the ~1.1 GiB of Linux file page cache left after process working memory under `mem_limit: 2g`, so queries remain CPU-bound (`~1.0` core, `1.25×–2.01×` slower than unrestricted). `ccnews` (1 452 MB on disk) exceeds the remaining page cache, triggering **LRU sequential-scan cache thrashing** on every flat scan: CPU utilization drops to `0.18–0.28` cores (72–82% disk I/O wait), wall latency increases `13.6×–24.4×`, and even `cpu_ms` increases `+24%–43%` from kernel page reclaim and I/O overhead.
2. **Higher single-core CPU efficiency on in-RAM datasets:** Pinning to 1 core reduced total `cpu_ms` by `13–24%` on `cohere`, `23–31%` on `nytimes`, and `43–46%` on `glove` (keeping `glove` Q1 wall slowdown to just `1.25×` despite losing `2.25 → 1.00` cores). On the unrestricted 16-vCPU dual-socket host, LanceDB's multi-threaded scan incurs cross-core synchronization and cache/NUMA contention that grows with row count at lower dimensionality.
3. **Linear scan-count scaling across queries:** Every exact search scans the full table, so single-scan queries (`Q2`, `Q5`, `Q7`, `Q9`) take almost identical time per dataset (`~0.32–1.23 s` unrestricted), 5-member batch queries (`Q3`, `Q4`, `Q6`, `Q8`, `Q12`) take `~5×` as long, and `Q11` (`m=200`, 201 scans) takes `~200×` as long. Metadata ID lookup (`Q10`) stays `12–21 ms` across all datasets.
4. **Ingest (`load`) scales independently of the 1-core cap:** Ingest is mostly single-threaded CSV parsing and Arrow/Lance writing (`1.08–1.12` cores unrestricted), so Test Set 2 shows virtually no penalty (`0.90×–1.02×`); on the two 768-dim datasets (`cohere` and `ccnews`), `LOAD_BATCH_ROWS=10000` actually sped up `load` by `9–10%` via better CPU cache locality.
5. **Minor measurement artifact (`cores = 1.01–1.05`):** The `db` container's 5-second Podman healthcheck spawns a short `python` probe inside the same cgroup (~70–100 ms CPU every 5 s, ~1.5% overhead), which accounts for `cores` slightly above `1.00` on 1-core runs (e.g., `1.05` on 3-second `Q8` when one probe landed inside the window).

## 9. User manual and reproduction

```bash
export DATA_HOST=~/ADB COMPOSE_PROJECT_NAME=lancedb07
podman compose -p lancedb07 build
podman compose -p lancedb07 up -d db

# Individual queries (Q1–Q12) via ./db from the repository folder (starts db if needed and maps
# ~/ADB and ./queries paths into the container; parameters for all datasets are in queries/<dataset>/test_plan.txt)
DS=~/ADB/cohere-small-100k
./db load cohere
./db exec 1  "$DS/test.csv" "$DS/ground_truth.csv"        # Q1: ground truth check
./db exec 2  "$DS/inputs/vector.csv" 10                   # Q2: kNN (k=10)
./db exec 3  "$DS/inputs/set.csv" 10                      # Q3: batch kNN
./db exec 4  "$DS/inputs/set.csv" 20                      # Q4: set kNN (k=20)
./db exec 5  "$DS/inputs/vector.csv" 0.235341             # Q5: sphere range
./db exec 6  "$DS/inputs/set.csv" 0.235341                # Q6: batch sphere range
./db exec 7  "$DS/inputs/vector.csv" 0.227959 0.237492    # Q7: donut range
./db exec 8  "$DS/inputs/set.csv" 0.235341                # Q8: batch sphere stats
./db exec 9  "$DS/inputs/pair.csv"                        # Q9: midpoint nearest neighbor
./db exec 10 100 109                                      # Q10: id range
./db exec 11 2000 "$DS/inputs/vector.csv" 200             # Q11: reverse kNN
./db exec 12 "$DS/inputs/set.csv" 10                      # Q12: outlier
./db clean

# Test Set 1 (unrestricted) -> results/test_<dataset>_unrestricted_<time>.csv
# (runs the shared server ~/ADB/<dataset>/test_plan.txt; parameter --queries 1,2,4,8,11 might be used to run a subset if running against a 12-query plan)
./db test all

# Test Set 2 (1 core via taskset -c 0, 2 GiB RAM via compose.limited.yaml, LOAD_BATCH_ROWS=10000)
# -> results/test_<dataset>_1cpu_2gb_<time>.csv
podman compose -p lancedb07 down
LIMITED=1 ./db test all

# Verify active Test Set 2 limits on the running db container
podman exec lancedb07_db_1 python -c "import os, urllib.request; print(os.sched_getaffinity(1), open('/sys/fs/cgroup/memory.max').read().strip(), urllib.request.urlopen('http://localhost:8000/health').read().decode())"

# Leave the shared server clean when finished
podman compose -p lancedb07 down

# the same without the wrapper
podman compose -p lancedb07 run --rm benchmark db exec 2 queries/cohere-small-100k/inputs/vector.csv 10

# datasets that are not on disk yet (needs DATASET, e.g. cohere-small-100k or all)
DATASET=cohere-small-100k podman compose --profile download run --rm download

# setup check against the loaded table (row count, dimension, no index, ground truth), and cleanup
podman compose -p lancedb07 exec db python scripts/check_setup.py --dataset cohere --all-queries
scripts/clean.sh
```

For multi-hour server runs over SSH (`tmux` is not installed on `isi2adb`), wrap the loop with `nohup ... > logs/run.log 2>&1 < /dev/null & disown` after verifying `loginctl enable-linger "$USER"`.

Without containers (development), after `uv sync --extra db`:

```bash
uv run uvicorn lancedb_bench.server:app --port 8000          # terminal 1
uv run db load cohere                                        # terminal 2
uv run db exec 2 queries/cohere-small-100k/inputs/vector.csv 10
uv run --extra db python scripts/test_goals.py               # end-to-end test on synthetic data
```

## 10. Self-evaluation

What works: all queries 1–12 run exactly (no index, flat scan) across all four shared datasets on the course server with `lancedb-compat==0.42.1`, passing the Query 1 ground-truth gate (`recall >= 0.999865`, `max_dist_err <= 8.9e-7`) in both unrestricted and `1cpu_2gb` profiles; `scripts/test_goals.py` verifies all queries against NumPy; `db test` records client latency, cgroup CPU time, busy cores, post-`load` and pre-`clean` live disk size (`0.06%–0.30%` overhead over raw float32), and bulk throughput; and `compose.limited.yaml` enforces the 1-core / 2 GiB RAM cap reliably under rootless Podman.

Identified shortcomings and mitigation strategies:

- **Exact flat scan speed without AVX2:** without a vector index and without AVX/AVX2/FMA on the course server's Ivy Bridge CPU, every search scans the whole table (`~0.32–1.23 s` per scan unrestricted), making multi-scan queries (`Q11`: 201 scans) and large ground-truth sweeps (`Q1` on `glove`: 10 000 scans, `2h 34m` unrestricted / `3h 12m` limited) slow. *Mitigation:* when approximate search (`recall >= 0.95`) is permitted, build an IVF_PQ or IVF_HNSW_SQ index (`table.create_index(...)`), and deploy on AVX2/AVX-512 hardware with the standard `lancedb` wheel.
- **Page-cache thrashing when dataset size exceeds RAM (`ccnews` under 2 GiB):** when the `1.45 GB` Lance table exceeded the container's ~1.1 GiB free page cache, sequential-scan LRU thrashing caused `13.6×–24.4×` wall-time slowdowns and dropped CPU utilization to `0.18–0.28` cores. *Mitigation:* store embeddings as `float16` (halving `ccnews` on-disk size to `~726 MB`, fitting cleanly inside 2 GiB RAM), use a quantized index, or provision RAM strictly larger than table size + ~1 GiB process headroom.
- **Multi-core scaling inefficiency on high-row, lower-dim scans (`glove`):** pinning to 1 core cut total `cpu_ms` by 43–46% on `glove`, showing significant multi-thread synchronization and NUMA contention on 16 vCPUs. *Mitigation:* cap LanceDB/DataFusion worker threads (`RAYON_NUM_THREADS` / Tokio runtime concurrency) and pin to a single NUMA socket rather than spanning all host cores.
- **Ingest memory spikes on large CSVs:** `LOAD_BATCH_ROWS=50000` spilled `1.09 GiB` to swap on `ccnews` under 2 GiB RAM because `parse_vectors()` holds the raw string list and joined string simultaneously. *Mitigation:* already mitigated via `LOAD_BATCH_ROWS=10000` (`1.96 MiB` swap peak); further improvement is possible by streaming/parsing CSV vector chunks directly in Arrow/Rust without materializing a joined Python string.
- **Measurement scope & minor healthcheck noise:** `db test` measures a single warm-cache run per step (no cold-cache runs or multi-run variance), and the 5-second container healthcheck adds ~1–2% CPU noise in the 1-core cgroup (`cores = 1.01–1.05`). *Mitigation:* disable or lengthen the healthcheck interval during timed runs, drop OS page cache for cold-cache tests, and average across repeated trials.
- Insert and delete operations are not part of the agreed common query list and are not implemented.
