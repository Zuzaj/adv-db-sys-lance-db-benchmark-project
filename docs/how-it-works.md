# How the code works

A walkthrough of the code as it is now. The README has the commands and the query definitions; this file explains what is behind them.

## 1. The big picture

```
 <DATA_HOST>/<dataset>/{train.csv, test.csv, ground_truth.csv, test_plan.txt, inputs/}
        | mounted read-only as /data in both containers
        v
 db container (Podman)                      HTTP :8000    benchmark container (client)
  server.py  FastAPI, stateless          <-------------   cli.py  db load | exec | clean | test
  goals.py   queries 2-12                  /load /clean   client.py  reads inputs, calls the server
  scripts/load.py  ddl.py  ingest.py       /goal/{n}      runner.py  the measured `db test` cycle
  measure.py cgroup CPU (+ optional RAM)   /search        results/test_<dataset>_<time>.csv
  LanceDB in /db, no index                 /measure/*
```

Design ideas:

1. **Two containers**, although LanceDB is an embedded library: it runs inside a stateless FastAPI service in the `db` container
   and the client has **no `lancedb` dependency**. This was agreed in class for all databases.
2. **One table, `vectors`**, for every dataset, one at a time. `<DB_URI>/loaded_dataset.txt` records which one is loaded;
   `db exec` therefore never takes a dataset name.
3. **No index.** Every search is an exact flat scan (`.bypass_vector_index()`), so results are exact and comparable with the other groups.
4. **The client reads the input files** and sends vectors; the server only runs queries. Timing happens on the client around the call,
   CPU time (and optional peak RAM when `MEASURE_RAM=1`) comes from the db container's cgroup between `POST /measure/start` and `/measure/stop`,
   and live `disk_mb` is returned by `POST /load`.

## 2. Repository map

| Path | Role |
|---|---|
| `compose.yaml`, `compose.limited.yaml`, `Dockerfile` | Podman setup; one Dockerfile (`ROLE=db` or `client`), unrestricted default + env-overridable 1-core / 2 GB override |
| `src/lancedb_bench/config.py` | paths, the dataset registry (`DATASETS`: name -> metric), short names, the loaded-dataset marker |
| `src/lancedb_bench/spec.py` | the queries 1-12: parameter types, validation, usage text, conversion for the wire |
| `src/lancedb_bench/data.py` | streaming CSV reading (`pyarrow.csv.open_csv`), ground truth reading |
| `src/lancedb_bench/goals.py` | queries 2-12 on the db side (exact search, ties by `(distance, id)`) |
| `src/lancedb_bench/server.py` | the HTTP wrapper |
| `src/lancedb_bench/measure.py` | the `Meter`: cgroup `cpu.stat` (and optional `memory.current` when `MEASURE_RAM=1`; process tree outside a cgroup) |
| `src/lancedb_bench/client.py` | HTTP client, input reading, query 1 (ground truth check) |
| `src/lancedb_bench/cli.py` | the `db` command and exit codes |
| `src/lancedb_bench/runner.py` | `db test`: load, test plan, clean, results CSV |
| `scripts/load.py`, `ddl.py`, `ingest.py` | what `db load` runs in the db container |
| `scripts/check_setup.py` | checks the loaded table against the files and the ground truth |
| `scripts/download.py` | fetches datasets from Hugging Face (`zuzaj/ADB`) |
| `scripts/make_query_inputs.py` | generates `queries/<dataset>/` |
| `scripts/test_goals.py` | end-to-end test on synthetic data |
| `scripts/clean.sh` | stops the containers, deletes `lancedb_data/` (keeps `results/` and `data/`) |

## 3. Loading (`db load`)

`cli.py` -> `Client.load` -> `POST /load` -> the server runs `python scripts/load.py --dataset X` in a child process (so a 5 GB
load does not block or bloat the web process) and then forgets its cached table handle. `load.py`:

1. `clear_loaded()`: until the load finishes nothing counts as loaded.
2. `ingest.py`: creates the empty table (`ddl.create_schema`: `id int64`, `vector fixed_size_list<float32>[dim]`), streams `train.csv`
   in 50,000-row batches, checks ids are row positions and the dimension is constant, then verifies the row count and a seeded sample of vectors.
3. `ddl.finalize_table`: `optimize(cleanup_older_than=0)` to compact and drop old versions; fails if an index exists.
4. `set_loaded(dataset)`.

## 4. Running a query (`db exec N ...`)

1. `spec.parse_params` converts the command-line strings (files become NumPy matrices; zero, NaN and infinite vectors are rejected -> exit 2).
2. Query 1 is orchestrated by the client: each test vector goes to `POST /search`, and the answer is compared with `ground_truth.csv`
   (exact matches, recall@k, distance ties, max distance error; passes at recall >= 0.95).
3. Queries 2-12: one `POST /goal/{n}`; the server validates against the loaded table (k, dimension) and calls `goals.goal_n`.
4. `goals.py` searches with `table.search(vec).distance_type(metric).bypass_vector_index().limit(k).select(["id", "_distance"])`;
   range queries use `distance_range` (half-open, so the upper bound is nudged by 1e-6 and post-filtered for inclusive bounds).
   Results are ordered by `(distance, id)` and printed as the stored vectors.
5. Exit codes: 0 success, 2 invalid parameters (HTTP 422), 1 anything else (including "nothing loaded").

## 5. The measured cycle (`db test`)

`runner.run_test` detects the active db container profile from `GET /health` (`cgroup_limits()`: `unrestricted` or e.g. `1cpu_2gb`,
overridable via `--tag`), loads the dataset (recording post-load `disk_mb` and load throughput), runs the selected lines of the plan once
(`--queries 2,4,8,11` filters query numbers, `--skip-q1` skips Q1; throughput is recorded only for bulk steps `load` and `Q1`), then cleans
(recording final pre-clean `disk_mb` right before dropping the table; `--keep` queries `GET /disk` instead).
For each step the client reads its inputs first (not timed), calls `/measure/start`, times the call, and calls `/measure/stop` to get
CPU time (and optional peak RAM if `MEASURE_RAM=1`) of the container. It writes `results/test_<dataset>_<profile>_<time>.csv` and prints a summary.

## 6. Limits and decisions

- Without an index every search scans the table: queries with many scans (Q3, Q4, Q12 per input vector, Q11) are slow on big datasets.
- `distance_range` returns too few rows with an IVF_PQ index in LanceDB 0.40.0; another reason for the flat scan.
- The server runs one worker, so the cached table handle and the meter are consistent.
- Vectors are always `fixed_size_list<float32>`; cosine `_distance` is `1 - cos`.
- Insert and delete queries are not part of the agreed list and are not implemented.

## 7. How to extend it

- **A new dataset:** put its folder in `DATA_HOST`, add one line to `DATASETS` in `config.py`.
- **A new query:** add its definition to `spec.GOALS`, its function to `goals.GOAL_FUNCTIONS`, extend `client.prepare` if it needs special
  input handling, and cover it in `scripts/test_goals.py`.
