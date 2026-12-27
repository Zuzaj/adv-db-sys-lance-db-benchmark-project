# AGENTS.md — LanceDB Vector Database Benchmark

Shared instructions for AI coding agents working on this repository.
If anything here contradicts what you observe in the code or runtime, trust your observation, note the difference, and update this file.

## 1. Project Overview

- **Course**: Advanced Database Systems 2026 (instructor: Igor Wojnicki), group `07-strycharz-jarlaczynska` (Zuzanna Jarlaczyńska, Tomasz Strycharz). Everything relevant must live on `main`.
- **Technology**: **LanceDB** (open-source, embedded, pinned `0.42.1`) built on Apache Arrow (`26.0.0`) and the Lance columnar format.
- **Architecture** (Podman only): two containers built from one [Dockerfile](Dockerfile) (`ROLE=db` vs `ROLE=client`), defined in [compose.yaml](compose.yaml):
  - **`db` (service `db`)**: embedded LanceDB behind a stateless FastAPI wrapper ([src/lancedb_bench/server.py](src/lancedb_bench/server.py)): `/load` (runs [scripts/load.py](scripts/load.py) in a child process and returns `disk_mb`), `/clean` (returns pre-clean `disk_mb` before dropping the table), `/disk`, `/goal/{n}` (queries 2-12), `/search` (one kNN search, used by query 1), `/measure/start|stop` (cgroup CPU time, optional RAM when `MEASURE_RAM=1`, [measure.py](src/lancedb_bench/measure.py)), `/health` (includes `cgroup_limits()`). Mounts the datasets read-only and `./lancedb_data`.
  - **`benchmark` (service `benchmark`)**: the client, with **no `lancedb` dependency**: `db load|exec|clean|test` ([cli.py](src/lancedb_bench/cli.py), including optional `--skip-q1`, `--queries 2,4,8,11`, and `--tag` on `db test`). Mounts the datasets and `./queries` read-only and `./results`. It reads the input files and the test plan, sends vectors over HTTP and times every step.
  - **`compose.limited.yaml`**: Podman override for Test Set 2 (`DB_CPUS:-1`, `DB_MEM_LIMIT:-2g`, `LOAD_BATCH_ROWS:-10000`), activated via `LIMITED=1 ./db ...`.
  - **`download` (profile `download`)**: the client image with the dataset folder read-write, fetches datasets from Hugging Face.
- **One table**: every dataset is loaded into the same table `vectors` (`config.TABLE_NAME`), one dataset at a time; the loaded dataset is recorded in `<DB_URI>/loaded_dataset.txt`. `db exec` never takes a dataset name. Short names `cohere`, `nytimes`, `ccnews`, `glove` (`config.ALIASES`).
- **Datasets**: 4 shared baseline CSV datasets (`cohere-small-100k`, `nytimes-256-angular`, `glove-200-angular`, `ccnews-nomic-768-normalized`) in `BASELINE_DATASETS`, plus optional `pubmed-arxiv` and `uform-wiki-1m` in `EXTRA_DATASETS` ([config.py](src/lancedb_bench/config.py)). Hosted on Hugging Face (`zuzaj/ADB`); on the course server in `~/ADB`. All use **cosine** distance.
- **Queries (agreed common list)**: `1-12`: input vectors are files (one comma-separated vector per line), output are stored vectors (comma-separated float32), the DB is searched as is (nothing excluded), ties by `(distance, id)`. Definitions follow group 02's pgvector implementation; see [queries/README.md](queries/README.md). Anything else (old id-based goals, insert/delete) does not exist.
- **Deeper documentation**: [README.md](README.md) (course checklist sections 1-10) and [docs/how-it-works.md](docs/how-it-works.md) (code walkthrough).

## 2. Repository Layout

```text
README.md                 Course documentation (checklist sections 1-10)
AGENTS.md                 This file (agent instructions)
docs/how-it-works.md      Code walkthrough
Dockerfile, compose.yaml, compose.limited.yaml  Podman setup (unrestricted by default; compose.limited.yaml caps db to 1 CPU / 2 GB RAM)
pyproject.toml            Pinned deps (base = client; extra `db` = LanceDB + FastAPI)
src/lancedb_bench/        config, spec, data, goals, server, measure, client, cli, runner, metrics
scripts/                  load.py, ddl.py, ingest.py, check_setup.py, download.py, make_query_inputs.py, test_goals.py, clean.sh
queries/<dataset>/        Generated inputs (vector.csv, set.csv, pair.csv) and test_plan.txt
results/                  db test output (results/test_<dataset>_<time>.csv); commit only small summaries
data/, db/                Not committed (datasets, LanceDB directory)
```

## 3. Common Commands

```bash
# Podman workflow (DATA_HOST = folder with the datasets, default ./data; on the server ~/ADB)
export DATA_HOST=~/ADB COMPOSE_PROJECT_NAME=lancedb07
podman compose build
podman compose up -d db
./db load cohere                                     # ./db = wrapper script around: podman compose run --rm -T benchmark db ...
./db exec 2 ~/ADB/cohere-small-100k/inputs/vector.csv 10
./db test cohere                                     # measured cycle -> results/test_<dataset>_<profile>_<time>.csv
LIMITED=1 ./db test all --queries 2,4,8,11           # Test Set 2 (1 core, 2 GB RAM via compose.limited.yaml)
./db clean
podman compose exec db python scripts/check_setup.py --dataset cohere
DATASET=cohere-small-100k podman compose --profile download run --rm download

# Native (development)
uv sync --extra db
uv run uvicorn lancedb_bench.server:app --port 8000      # terminal 1
uv run db load cohere                                    # terminal 2
uv run --extra db python scripts/test_goals.py           # end-to-end test on synthetic data (run it after every change)
```

Environment overrides: `DATA_DIR` (`./data`), `DB_URI` (`./lancedb_data`), `RESULTS_DIR` (`./results`), `SERVER_URL` (`http://localhost:8000`), `DATASET` (helper scripts only), `LOAD_BATCH_ROWS` (`50000`), `RANDOM_SEED` (`42`), `MEASURE_RAM` (`0`; set `1` to enable optional RAM sampling). The compose file sets no CPU or memory limits (64 GB RAM, ~100 GB disk, many cores; rootless Podman there has no `cpuset` controller).

## 4. Verified LanceDB Facts & Pitfalls (observed on 0.40.0, code tested on 0.42.1)

- **Non-deprecated APIs only**:
  - Empty table creation: `db.create_table(name, schema=schema, mode="overwrite")` (there is no `create_empty_table`).
  - **No indexes are created** (agreed rule: no index if the technology can run without one). Search is an exact flat scan via `.bypass_vector_index()`; `table.create_index(...)` is not used.
  - Queries: `.distance_type(metric)`, `.bypass_vector_index().distance_range(...)`, `table.count_rows(filter=...)`.
  - **Do not use** deprecated spellings: `create_index(metric=..., index_type=...)`, `create_scalar_index(...)`, or `.metric(...)`.
- **`distance_range` only with `bypass_vector_index()`**: with an IVF_PQ index in 0.40.0 it returns far too few rows (1 instead of 43 on glove-200). Range queries (5-8, 11) use the flat scan (exact, about 0.13 s per member on glove-200). It is half-open `[lower, upper)`: nudge `upper` by `+1e-6` and post-filter for inclusive bounds. Always pass `.limit(...)` explicitly (defaults to `10` if omitted).
- **No index, no index seed**: searches are deterministic; `RANDOM_SEED` only fixes sampling/spot-checks.
- **Vector dtype**: Always store `fixed_size_list<float32>[dim]`. LanceDB cannot index `uint8` vectors with L2.
- **CPU without AVX2**: the normal `lancedb` wheels are compiled with `target-cpu=haswell` (AVX2/FMA/F16C) and die with SIGILL on older CPUs (the course server, Xeon E5-2609 v2; lancedb#3324). On x86-64 Linux `pyproject.toml` installs `lancedb-compat==0.42.1` (same release and `lancedb` module, built for pre-Haswell CPUs; the 0.40.0 compat wheel is not importable because it looks up the version of a `lancedb` distribution); other platforms use `lancedb==0.42.1`. Fallback: `LANCEDB_FROM_SOURCE=1 podman compose build` compiles LanceDB with `RUSTFLAGS="-C target-cpu=x86-64-v2"` (see the [Dockerfile](Dockerfile)).
- **Explicit exact search**: always call `.bypass_vector_index()` so a stray index can never make a query approximate (`check_setup.py` fails if the table has an index).
- **Select `_distance` explicitly**: Call `.select(["id", "_distance"])` on vector searches — LanceDB appends `_distance` anyway and logs a warning per query if omitted.
- **Metric conventions**: Cosine `_distance` is `1 - cosine_similarity` (matches ground truth to `~1e-7`). L2 `_distance` in LanceDB is squared L2.
- **No exclusion**: queries 2-12 search the database as is, so a stored input vector is returned at distance `0` (as in the other groups' implementations).
- **Versioning & disk cleanup**: Every write/optimize creates a new table version. Run `table.optimize(cleanup_older_than=timedelta(0))` before measuring live disk size. `db load` does this, and the server forgets its cached table handle afterwards.
- **Timing hygiene**: Never convert results to Python dicts or serialize large vectors inside timed regions. Record whether runs are warm or cold.
- **Streaming large CSVs**: `train.csv` files are up to 5.2 GB. Stream via `pyarrow.csv.open_csv` ([src/lancedb_bench/data.py](src/lancedb_bench/data.py)); never load full CSVs into RAM.

## 5. Working Agreements

- **Never invent numbers**: Every metric, latency, recall, or size in docs/reports must come from an actual executed run with hardware, OS/container limits, library versions, and warm/cold status recorded.
- **Keep it minimal and readable**: Python 3.12+, lightweight type hints, clear function boundaries, pinned dependencies in [pyproject.toml](pyproject.toml) / `uv.lock`, no unnecessary frameworks.
- **Fail loudly & stay idempotent**: Validate assumptions (ID = 0-based row position, dimensions, parameter bounds) and return CLI exit codes `0` (success), `2` (invalid parameters), `1` (other failure).
- **Git hygiene**: Never commit `data/`, `db/`, `.venv/`, `.local/`, or large artifacts. Commit only code, docs, and small CSV/Markdown result summaries.
- **README checklist**: Keep [README.md](README.md) aligned with the course's 10 required sections: (1) choice of technology, (2) architecture, (3) prerequisites, (4) installation & setup, (5) design & implementation, (6) goals & queries, (7) roles, (8) results, (9) user manual & reproduction, (10) self-evaluation.
