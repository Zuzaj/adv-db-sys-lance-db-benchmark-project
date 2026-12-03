# AGENTS.md — LanceDB Vector Database Benchmark

Shared instructions for AI coding agents working on this repository.
If anything here contradicts what you observe in the code or runtime, trust your observation, note the difference, and update this file.

## 1. Project Overview

- **Course**: Advanced Database Systems 2026 (instructor: Igor Wojnicki), group `07-strycharz-jarlaczynska` (Zuzanna Jarlaczyńska, Tomasz Strycharz). Everything relevant must live on `main`.
- **Technology**: **LanceDB** (open-source, embedded, pinned `0.40.0`) built on Apache Arrow (`26.0.0`) and the Lance columnar format.
- **Architecture**: Two-container setup ([Dockerfile](Dockerfile), [docker-compose.yml](docker-compose.yml)) built from one Dockerfile (`ROLE=db` vs `ROLE=client`):
  - **`db` container (`lancedb_server`)**: Embedded LanceDB behind a thin FastAPI wrapper ([src/lancedb_bench/server.py](src/lancedb_bench/server.py)). Mounts `./data` read-only (`/data`), stores tables in `./db` (`/db`), and writes CSV results to `./results` (`/results`).
  - **`populate` service**: Same `db` image, run once to ingest `train.csv` and build indexes.
  - **`benchmark` container (`client`)**: Runs `db <goal> <params...>` ([src/lancedb_bench/cli.py](src/lancedb_bench/cli.py)) and [scripts/bench.py](scripts/bench.py) over HTTP. Holds **no dataset files and no `lancedb` dependency**.
- **Datasets**: Prepared CSVs (`train.csv`, `test.csv`, `ground_truth.csv`, `manifest.json`) hosted on Hugging Face (`zuzaj/ADB`) and registered in `DATASETS` in [src/lancedb_bench/config.py](src/lancedb_bench/config.py). All current datasets use **cosine** distance.
- **Deeper documentation**: See [README.md](README.md) (course checklist sections 1–10, results, reproduction) and [docs/how-it-works.md](docs/how-it-works.md) (file-by-file code walkthrough).

## 2. Repository Layout

```text
README.md               Course documentation (checklist sections 1-10)
AGENTS.md               This file (agent instructions)
docs/how-it-works.md    Detailed code walkthrough
Dockerfile              Multi-role image (ROLE=db | client) using uv
docker-compose.yml      Services: db, populate, benchmark
pyproject.toml          Pinned deps (base = client; extra `db` = LanceDB + FastAPI)
src/lancedb_bench/      Package: config, spec, data, metrics, results, goals, server, client, cli
scripts/                download.py, populate.py, ingest.py, build_index.py, check_setup.py, bench.py
results/                Committed small CSV summaries (build.csv, search.csv)
data/                   Not committed (downloaded CSVs)
db/                     Not committed (LanceDB directory)
```

## 3. Common Commands

```bash
# Native install
uv sync                  # client side only (no lancedb)
uv sync --extra db       # full db + client environment

# Download datasets to ./data/<dataset>/
uv run python scripts/download.py --dataset cohere-small-100k

# Docker two-container workflow (default DATASET=glove-200-angular, or `all`)
docker compose build
docker compose up -d db
DATASET=cohere-small-100k docker compose run --rm populate
DATASET=cohere-small-100k docker compose run --rm populate python scripts/check_setup.py
DATASET=cohere-small-100k docker compose run --rm benchmark db 1 42 10
DATASET=cohere-small-100k docker compose run --rm benchmark

# Native two-terminal workflow
DATASET=cohere-small-100k uv run python scripts/populate.py
DATASET=cohere-small-100k uv run uvicorn lancedb_bench.server:app --port 8000
DATASET=cohere-small-100k uv run db 1 42 10
```

Environment overrides: `DATA_DIR` (`./data`), `DB_URI` (`./db`), `RESULTS_DIR` (`./results`), `SERVER_URL` (`http://localhost:8000`), `DATASET`, `GROUP`, `NPROBES`, `REFINE_FACTOR`, `NPROBES_SETTINGS`.

## 4. Verified LanceDB 0.40.0 Facts & Pitfalls

- **Non-deprecated APIs only**:
  - Use `table.create_index("vector", config=IvfPq(distance_type=..., num_partitions=..., num_sub_vectors=...))`, `BTree()`, `Bitmap()`.
  - Use `.distance_type(metric)` on queries.
  - **Do not use** deprecated spellings: `create_index(metric=..., index_type=...)`, `create_scalar_index(...)`, or `.metric(...)`.
- **Vector dtype**: Always store `fixed_size_list<float32>[dim]`. LanceDB cannot index `uint8` vectors with L2.
- **Explicit `nprobes`**: LanceDB auto-tunes `nprobes` if omitted (and filtered queries may scan extra partitions). Always pass `.nprobes(...)` and `.refine_factor(...)` explicitly.
- **Select `_distance` explicitly**: Call `.select(["id", "_distance"])` on vector searches — LanceDB appends `_distance` anyway and logs a warning per query if omitted.
- **Exact search**: Use `.bypass_vector_index()` for brute-force ground-truth verification.
- **Metric conventions**: Cosine `_distance` is `1 - cosine_similarity` (matches ground truth to `~1e-7` across all 6 datasets). L2 `_distance` in LanceDB is squared L2. Index metric and query metric must always match.
- **PQ constraint**: `num_sub_vectors` must evenly divide vector dimension `dim`.
- **Self-match exclusion**: Stored-vector neighbor queries return the query vector itself at distance `0`; request `k + 1` (or `k + len(excluded)`) and filter out excluded IDs.
- **Versioning & disk cleanup**: Every write/index/optimize creates a new table version. Run `table.optimize(cleanup_older_than=timedelta(0))` before measuring live disk size. Because cleanup deletes old versions, running servers may hold stale handles — [server.py](src/lancedb_bench/server.py) retries once after reopening and exposes `POST /reload`.
- **Timing hygiene**: Never convert results to Python dicts or load full vectors inside timed regions. Record whether runs are warm or cold (page cache significantly lowers latency).
- **Streaming large CSVs**: `train.csv` files are up to 5.2 GB. Stream via `pyarrow.csv.open_csv` ([src/lancedb_bench/data.py](src/lancedb_bench/data.py)); never load full CSVs into RAM.

## 5. Working Agreements

- **Never invent numbers**: Every metric, latency, recall, or size in docs/reports must come from an actual executed run with hardware, OS/container limits, library versions, and warm/cold status recorded.
- **Keep it minimal and readable**: Python 3.12+, lightweight type hints, clear function boundaries, pinned dependencies in [pyproject.toml](pyproject.toml) / `uv.lock`, no unnecessary frameworks.
- **Fail loudly & stay idempotent**: Validate assumptions (ID = 0-based row position, dimensions, parameter bounds) and return CLI exit codes `0` (success), `2` (invalid parameters), `1` (other failure).
- **Git hygiene**: Never commit `data/`, `db/`, `.venv/`, `.local/`, or large artifacts. Commit only code, docs, and small CSV/Markdown result summaries.
- **README checklist**: Keep [README.md](README.md) aligned with the course's 10 required sections: (1) choice of technology, (2) architecture, (3) prerequisites, (4) installation & setup, (5) design & implementation, (6) goals & queries, (7) roles, (8) results, (9) user manual & reproduction, (10) self-evaluation.
