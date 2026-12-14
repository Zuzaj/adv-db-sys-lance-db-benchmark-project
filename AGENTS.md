# AGENTS.md — LanceDB Vector Database Benchmark

Shared instructions for AI coding agents working on this repository.
If anything here contradicts what you observe in the code or runtime, trust your observation, note the difference, and update this file.

## 1. Project Overview

- **Course**: Advanced Database Systems 2026 (instructor: Igor Wojnicki), group `07-strycharz-jarlaczynska` (Zuzanna Jarlaczyńska, Tomasz Strycharz). Everything relevant must live on `main`.
- **Technology**: **LanceDB** (open-source, embedded, pinned `0.40.0`) built on Apache Arrow (`26.0.0`) and the Lance columnar format.
- **Architecture**: Two-container setup ([Dockerfile](Dockerfile), [docker-compose.yml](docker-compose.yml)) built from one Dockerfile (`ROLE=db` vs `ROLE=client`), plus [docker-compose.local.yml](docker-compose.local.yml) for 4 GB local runs:
  - **`db` container (`lancedb_server`)**: Embedded LanceDB behind a stateless FastAPI wrapper ([src/lancedb_bench/server.py](src/lancedb_bench/server.py)) exposing `/goal/{n}` and `POST /search` (raw float32 body → `ids` + internal `db_ms`). Mounts `./data:ro`, `./db`, and `./results`.
  - **`populate` service**: Same `db` image, run once to execute two-part DDL ([scripts/ddl.py](scripts/ddl.py)), stream `train.csv` in 50,000-row batches, build indexes, and write `results/build.csv`.
  - **`benchmark` container (`client`)**: Runs `db load|exec|clean|test` ([src/lancedb_bench/cli.py](src/lancedb_bench/cli.py)) and [scripts/bench.py](scripts/bench.py) over HTTP. Mounts `./data:ro`, `./queries:ro` (input vector files) and `./results`; it reads the input files and sends vectors to the server. Goal 1 is the ground truth check; `bench.py` does per-query client timing and recall, with **no `lancedb` dependency**.
  - **`download` service**: Client image mounting `./data` read-write to download datasets from Hugging Face and print sizes + SHA-256 checksums.
- **One table**: every dataset is loaded into the same table `vectors` (`config.TABLE_NAME`), one dataset at a time; the loaded dataset is recorded in `<DB_URI>/loaded_dataset.txt`. `db exec` never takes a dataset name. Short names `cohere`, `nytimes`, `ccnews`, `glove` (`config.ALIASES`).
- **Datasets**: 5 baseline CSV datasets (`cohere-small-100k`, `nytimes-256-angular`, `pubmed-arxiv`, `glove-200-angular`, `ccnews-nomic-768-normalized`) in `BASELINE_DATASETS`, plus optional `uform-wiki-1m` in `EXTRA_DATASETS` ([src/lancedb_bench/config.py](src/lancedb_bench/config.py)). Hosted on Hugging Face (`zuzaj/ADB`). All use **cosine** distance.
- **Active Goals (agreed common query list)**: `1–12` — input vectors are files (one comma-separated vector per line), output are stored vectors (comma-separated float32), the DB is searched as is (nothing excluded), ties by `(distance, id)`. Definitions follow group 02's pgvector implementation (`db exec N ...`); see [queries/README.md](queries/README.md). Old id-based goals `13`, `14`, `17` were removed. Legacy K-means / modulo-filter code is preserved unused in [src/lancedb_bench/legacy_goals.py](src/lancedb_bench/legacy_goals.py).
- **Deeper documentation**: See [README.md](README.md) (course checklist sections 1–10, results, reproduction) and [docs/how-it-works.md](docs/how-it-works.md) (file-by-file code walkthrough).

## 2. Repository Layout

```text
README.md                 Course documentation (checklist sections 1-10)
AGENTS.md                 This file (agent instructions)
docs/how-it-works.md      Detailed code walkthrough
Dockerfile                Multi-role image (ROLE=db | client) using uv
docker-compose.yml        Services: db (12g/4c), populate, benchmark (2g/1c), download
docker-compose.local.yml  Local override capping db to 4g/2c and benchmark to 1g/1c
pyproject.toml            Pinned deps (base = client; extra `db` = LanceDB + FastAPI)
src/lancedb_bench/        Package: config, spec, data, metrics, results, goals, legacy_goals, server, client, cli
scripts/                  ddl.py, download.py, populate.py, ingest.py, build_index.py, check_setup.py, bench.py
results/                  Committed CSV summaries (build.csv, search.csv; older runs in results/legacy/)
data/                     Not committed (downloaded CSVs)
db/                       Not committed (LanceDB directory)
```

## 3. Common Commands

```bash
# Native install
uv sync                  # client side only (no lancedb)
uv sync --extra db       # full db + client environment

# Download datasets to ./data/<dataset>/ (prints size & SHA-256)
DATASET=cohere-small-100k docker compose run --rm download
# or natively:
uv run python scripts/download.py --dataset cohere-small-100k

# Docker two-container workflow (default DATASET=glove-200-angular, or `all` = 5 baseline datasets)
# Add `-f docker-compose.yml -f docker-compose.local.yml` for 4 GB local dev limits
docker compose build
docker compose up -d db
DATASET=cohere-small-100k docker compose run --rm populate
DATASET=cohere-small-100k docker compose run --rm populate python scripts/check_setup.py
DATASET=cohere-small-100k docker compose run --rm benchmark db exec 2 queries/cohere-small-100k/vector.csv 10
DATASET=cohere-small-100k docker compose run --rm benchmark
docker compose run --rm benchmark db load cohere     # agreed CLI: load | exec <query> <params> | clean | test <dataset>
docker compose run --rm benchmark db test cohere     # measured cycle -> results/test_<dataset>_<time>.csv

# Standalone two-part DDL
DATASET=cohere-small-100k uv run python scripts/ddl.py --part schema
DATASET=cohere-small-100k uv run python scripts/ddl.py --part index

# Native two-terminal workflow
DATASET=cohere-small-100k uv run python scripts/populate.py
DATASET=cohere-small-100k uv run uvicorn lancedb_bench.server:app --port 8000
DATASET=cohere-small-100k uv run db exec 2 queries/cohere-small-100k/vector.csv 10
```

Environment overrides: `DATA_DIR` (`./data`), `DB_URI` (`./db`), `RESULTS_DIR` (`./results`), `SERVER_URL` (`http://localhost:8000`), `DATASET`, `GROUP`, `NPROBES`, `REFINE_FACTOR`, `NPROBES_SETTINGS`, `LOAD_BATCH_ROWS` (`50000`), `RANDOM_SEED` (`42`), `DB_CPUSET`, `DB_MEM_LIMIT`, `CLIENT_CPUSET`, `CLIENT_MEM_LIMIT`.

## 4. Verified LanceDB 0.40.0 Facts & Pitfalls

- **Non-deprecated APIs only**:
  - Empty table creation: `db.create_table(name, schema=schema, mode="overwrite")` (there is no `create_empty_table` in `0.40.0`).
  - Indexes: `table.create_index("vector", config=IvfPq(distance_type=..., num_partitions=..., num_sub_vectors=...))`, `BTree()`, `Bitmap()`.
  - Queries: `.distance_type(metric)`, `.bypass_vector_index().distance_range(...)`, `table.count_rows(filter=...)`.
  - **Do not use** deprecated spellings: `create_index(metric=..., index_type=...)`, `create_scalar_index(...)`, or `.metric(...)`.
- **`distance_range` only with `bypass_vector_index()`**: with the IVF_PQ index in 0.40.0 it returns far too few rows (1 instead of 43 on glove-200). Range goals 6, 10, 11 use the flat scan (exact, about 0.13 s per member on glove-200). It is half-open `[lower, upper)`: nudge `upper` by `+1e-6` and post-filter for inclusive bounds. Always pass `.limit(...)` explicitly (defaults to `10` if omitted).
- **No seed on `IvfPq` in `0.40.0`**: `IvfPq` does not expose a random seed parameter; fix `RANDOM_SEED` for sampling/spot-checks and note non-determinism in reports.
- **Vector dtype**: Always store `fixed_size_list<float32>[dim]`. LanceDB cannot index `uint8` vectors with L2.
- **Explicit `nprobes`**: LanceDB auto-tunes `nprobes` if omitted. Always pass `.nprobes(...)` and `.refine_factor(...)` explicitly.
- **Select `_distance` explicitly**: Call `.select(["id", "_distance"])` on vector searches — LanceDB appends `_distance` anyway and logs a warning per query if omitted.
- **Exact search**: Use `.bypass_vector_index()` for brute-force ground-truth verification.
- **Metric conventions**: Cosine `_distance` is `1 - cosine_similarity` (matches ground truth to `~1e-7`). L2 `_distance` in LanceDB is squared L2. Index metric and query metric must always match.
- **PQ constraint**: `num_sub_vectors` must evenly divide vector dimension `dim`.
- **No exclusion**: goals 2–12 search the database as is, so a stored input vector is returned at distance `0` (as in the other groups' implementations). Only the legacy `neighbors_of` helper still drops the vector itself.
- **Versioning & disk cleanup**: Every write/index/optimize creates a new table version. Run `table.optimize(cleanup_older_than=timedelta(0))` before measuring live disk size. Because cleanup deletes old versions, running servers may hold stale handles — [server.py](src/lancedb_bench/server.py) retries once after reopening and exposes `POST /reload`.
- **Timing hygiene**: Never convert results to Python dicts or serialize large vectors inside timed regions. Record whether runs are warm or cold.
- **Streaming large CSVs**: `train.csv` files are up to 5.2 GB. Stream via `pyarrow.csv.open_csv` ([src/lancedb_bench/data.py](src/lancedb_bench/data.py)); never load full CSVs into RAM.

## 5. Working Agreements

- **Never invent numbers**: Every metric, latency, recall, or size in docs/reports must come from an actual executed run with hardware, OS/container limits, library versions, and warm/cold status recorded.
- **Keep it minimal and readable**: Python 3.12+, lightweight type hints, clear function boundaries, pinned dependencies in [pyproject.toml](pyproject.toml) / `uv.lock`, no unnecessary frameworks.
- **Fail loudly & stay idempotent**: Validate assumptions (ID = 0-based row position, dimensions, parameter bounds) and return CLI exit codes `0` (success), `2` (invalid parameters), `1` (other failure).
- **Git hygiene**: Never commit `data/`, `db/`, `.venv/`, `.local/`, or large artifacts. Commit only code, docs, and small CSV/Markdown result summaries.
- **README checklist**: Keep [README.md](README.md) aligned with the course's 10 required sections: (1) choice of technology, (2) architecture, (3) prerequisites, (4) installation & setup, (5) design & implementation, (6) goals & queries, (7) roles, (8) results, (9) user manual & reproduction, (10) self-evaluation.
