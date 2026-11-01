# Advanced Database Systems 2026: LanceDB benchmark

Authors: Zuzanna Jarlaczyńska, Tomasz Strycharz
Course: Advanced Database Systems 2026

Vector-search benchmark of **LanceDB** (open-source, embedded) on chosen datasets.
The first (test) dataset is `glove-200-cosine` (1,192,514 vectors, 200 dimensions, cosine distance); other datasets
plug in without code changes (section 4).

> Status: work in progress. Goals 2-7 and the common performance protocol are still being defined in class.
> Numbers below come from a macOS laptop, not from the final Linux setup (see section 8).

## 1. Choice of technology

LanceDB is an embedded vector database built on the Lance columnar format and Apache Arrow. It runs inside the
calling process and stores tables and indexes in a local directory, like SQLite or DuckDB. There is no server to
install, which fits the "as light as possible" requirement.

- Schema is defined in code (Arrow schema) instead of SQL `CREATE TABLE`.
- Vector index used here: IVF-PQ (k-means partitions, product-quantized vectors). Scalar index used here: BTree.

### How data is stored

A database is a plain folder (`DB_URI`); each table is a subfolder `<name>.lance/` (observed in this project):

| Folder | Contents |
|---|---|
| `data/` | The rows, in Lance's columnar file format. Fragment files are immutable. |
| `_versions/` | One manifest per table version: schema, fragment list, row counts, indexes. |
| `_transactions/` | One small file per commit. |
| `_indices/<uuid>/` | One folder per index build: IVF_PQ is `index.idx` (centroids, codebook) plus `auxiliary.idx` (compressed vectors); BTree is `page_data.lance` plus `page_lookup.lance`. |

- **Versioning:** every write, index build or `optimize()` creates a new version, and old files stay on disk until cleaned up
  (`optimize(cleanup_older_than=...)`). Re-running ingest or indexing can therefore leave the folder about twice the live size,
  so clean up before measuring disk size.
- **Metadata:** our tables hold only `id` and `vector`. LanceDB keeps the schema, fragments, row counts and index settings
  (including the metric) in the manifests. The dataset name and its distance metric are not stored in the database; the scripts
  read them from the HDF5 file, and the query's `distance_type` must match the index's metric.
- **Concurrent access:** there is no server, so each client opens the folder in its own process. Several readers at once work
  (tested with the HTTP server and the harness on the same table). Writers commit atomically and each reader sees one version;
  concurrent writers can conflict and retry. This is from the LanceDB documentation and was not tested here.
- **Storage location:** local disk in this project. LanceDB can also use S3, GCS or Azure (documentation, not tested).

### Available indexes

Names available in `lancedb.index` (version 0.40.0); only `IvfPq` and `BTree` were built and tested here, the descriptions of the others come from the documentation:

| Kind | Index | Idea |
|---|---|---|
| Vector | `IvfPq` (used) | Partitions plus 1-byte codes per sub-vector: small and fast, lossy. |
| Vector | `IvfFlat` | Partitions with raw vectors: larger, no compression loss. |
| Vector | `IvfSq` | Partitions with 8-bit scalar quantization. |
| Vector | `IvfRq` | Partitions with binary quantization. |
| Vector | `IvfHnswPq`, `IvfHnswSq`, `IvfHnswFlat` (also `HnswPq`, `HnswSq`, `HnswFlat`) | A graph inside each partition. |
| Scalar | `BTree` (used), `Bitmap`, `LabelList` | Lookups and filters on id, low-cardinality and list columns. |
| Text | `FTS` | Full-text search. |

Without a vector index, search scans the whole table (exact, about 109 ms per query on glove-200).

How IVF-PQ answers a query, with the glove-200 numbers: k-means splits the vectors into 512 partitions; each 200-dimension
vector is cut into 25 chunks of 8 dimensions, and each chunk is replaced by a 1-byte code (800 bytes become 25, about 30 MB
for 1.19M vectors). A query is compared with the partition centroids, the compressed vectors of the `nprobes` nearest
partitions are scanned, `k x refine_factor` candidates are kept, and their full vectors are fetched from `data/` and re-ranked
with exact distances. Because compression is lossy, recall stops improving with `nprobes` at some point; more sub-vectors
or a larger `refine_factor` reduce the loss (section 8).

## 2. Architecture

```
HDF5 file (data/)  --ingest-->  LanceDB directory (db/)  <--search--  db CLI / bench scripts
                                  one table per dataset: id int64, vector fixed_size_list<float32>[dim]
                                  indexes: IVF_PQ on vector (cosine), BTree on id
```

Main path: one process, LanceDB embedded in the benchmark code (one container when run with Docker).

Side experiment (optional): `src/lancedb_bench/server.py` wraps the same table in a FastAPI
service, and `src/lancedb_bench/harness.py` measures client-side total latency, engine latency, and the
difference (HTTP wrapper overhead). It needs the `server` extra and is not used by anything else.

| Path | Purpose |
|---|---|
| `scripts/download.py` | Fetch the dataset, print size and SHA-256 |
| `scripts/inspect_hdf5.py` | Check dataset assumptions, write `results/<dataset>/dataset_check.md` |
| `scripts/ingest.py` | Stream the vectors into LanceDB and verify them |
| `scripts/build_index.py` | Build IVF_PQ and BTree indexes, `optimize()`, print sizes |
| `scripts/exact_check.py` | Compare exact search with the file's ground truth |
| `scripts/bench.py` | Latency, QPS and recall protocol, one CSV row per configuration and k |
| `scripts/build_sweep.py` | Index build sweep (partitions, sub-vectors) |
| `src/lancedb_bench/cli.py` | The `db` command |
| `src/lancedb_bench/config.py`, `metrics.py` | Paths and per-dataset settings read from the data file; recall, latency and size helpers |
| `src/lancedb_bench/server.py`, `harness.py` | HTTP side experiment |
| `results/<dataset>/` | Result CSVs and dataset check, one folder per dataset |

## 3. Prerequisites

- Linux (macOS also works natively; numbers differ, see section 8)
- Python 3.12 and [`uv`](https://docs.astral.sh/uv/)
- Free memory for dataset and database (exact numbers to be defined after aligning on datasets with reset of the groups)
- Optional: Docker or Podman with Compose

Pinned versions (`pyproject.toml`, `uv.lock`): lancedb 0.40.0, pyarrow 26.0.0, numpy 2.4.4, h5py 3.16.0,
scikit-learn 1.8.0, psutil 7.2.2.

## 4. Installation and setup

```bash
uv sync
```

Paths default to `./data`, `./db`, `./results` and can be overridden with `DATA_DIR`, `DB_URI`, `RESULTS_DIR`.

### Datasets: selecting and adding

The dataset is named after its VIBE file without the extension (`glove-200-cosine` for `glove-200-cosine.hdf5`).
Every script takes `--dataset <name>`; `db` and the HTTP experiment read the `DATASET` environment variable.
The default for now is `glove-200-cosine`.

To add a dataset, run the same scripts with its name, for example:

```bash
uv run python scripts/download.py --dataset <vibe-name>
uv run python scripts/ingest.py --dataset <vibe-name>
```

No code change is needed. From the HDF5 file the scripts take the vector count, dimension and distance metric
(`distance` attribute: cosine, euclidean/l2, dot). Each dataset gets its own table in `./db`, so datasets do not
overwrite each other, and its own folder in `results/`. A file that is not on VIBE works too if you put it in
`data/<name>.hdf5` with the VIBE layout (`train`, `test`, `neighbors`, `distances`, attributes `distance` and `point_type`).

Index parameters default to about 2,300 vectors per partition and dimension/8 sub-vectors
(`config.index_defaults`: 512 partitions and 25 sub-vectors for glove-200); override with
`build_index.py --partitions N --sub-vectors M`. The CLI's `nprobes` and `refine_factor` are fixed constants in
`cli.py` and were tuned only for glove-200.

Limits: binary vectors and unknown `distance` values stop with an error. LanceDB's L2 `_distance` is the squared
distance, so run `scripts/exact_check.py` on every new dataset and compare against the file's `distances`.
The scripts were also run end to end on a small generated Euclidean dataset (20,000 vectors, 96 dimensions) to
check that nothing is specific to glove-200; that dataset is not part of the repo.

## 5. Design and implementation process

1. **Dataset (first test dataset).** VIBE `glove-200-cosine`. `scripts/inspect_hdf5.py` confirmed: `train` is 1,192,514 x 200, `test` is
   1,000 x 200, `neighbors` is 1000 x 100 (int64), vectors are not unit length (norms 0.03 to 16.6, so cosine is used
   everywhere), and all neighbor ids are valid and evenly spread over the id range.
2. **Schema (DDL as code).** `id: int64` (row position in `train`), `vector: fixed_size_list<float32>[200]`.
   Vectors must be float32: LanceDB cannot index uint8 vectors with L2.
3. **Ingest.** `train` is streamed in batches of 50,000 rows, so the full array is never in memory.
   Checks: row count equals the file, random stored vectors equal the file's.
4. **Index.** IVF_PQ with cosine distance, 512 partitions, 25 sub-vectors (200 / 8), plus a BTree on `id`.
5. **Correctness.** Exact search (`bypass_vector_index`) was compared with the file's ground truth.
6. **Benchmark.** `scripts/bench.py` and `scripts/build_sweep.py`.

## 6. Goals and how they are addressed

The goals not yet defined, but we tested some examples

| Goal | Command | Logic |
|---|---|---|
| 1 | `db 1 <id> <k>` | Look up the vector by id (`where id = <id>`, served by the BTree), search `k+1` neighbors with cosine distance, drop the vector itself, print `k`. |
| 8 | `db 8 <n_queries> <k>` | Run the first `n` test queries, compute recall@k against the file's `neighbors`, and print latency percentiles. |

Both use `nprobes=100` and `refine_factor=20` on the reference index (set in `cli.py`). The vector query is:

```python
table.search(vec).distance_type("cosine").nprobes(100).refine_factor(20).limit(k).select(["id", "_distance"])
```

Example: `db 1 443321 4` returns the 4 nearest neighbors of vector 443321 (ids 768758, 395083, 977806, 451361).

## 7. Roles

TBA


## 8. Results

All numbers: Apple M3, 8 cores, 17 GB RAM, macOS, laptop on battery, native (no Docker), Python 3.12.12,
lancedb 0.40.0. Warm runs only (no cold-cache run). Search threads were not pinned. Treat them as a smoke test, not
the final measurement, which should be redone on native Linux with the agreed limits.

**Dataset check, ingest, index** (`results/glove-200-cosine/dataset_check.md`):

- Ingest: 1,192,514 rows in 0.7 s, peak RSS 559 MB. The database is 913 MB after ingest and 987 MB with indexes after `optimize()`.
- Reference index build (512 partitions, 25 sub-vectors): 21.1, 23.0 and 21.4 s over three builds. Index size 33.7 MB.

**Correctness** (`scripts/exact_check.py`, 20 queries): exact recall@100 is 1.0 with the same ids at the same ranks,
so `neighbors` are 0-based row positions. `_distance` is cosine distance (1 - similarity, not squared); it
differs from the file's `distances` by at most 1.8e-07.

**Query sweep** (`results/glove-200-cosine/bench_sweep.csv`: 200 warm-up queries, 3 passes over 1,000 queries, reference index):

| nprobes | refine | recall@10 | p50 | QPS |
|---|---|---|---|---|
| 1 | 1 | 0.235 | 1.2 ms | 810 |
| 20 | 5 | 0.604 | 2.2 ms | 445 |
| 20 | 20 | 0.726 | 2.9 ms | 345 |
| 100 | 20 | 0.796 | 6.9 ms | 146 |
| 200 | 20 | 0.808 | 11.5 ms | 87 |
| exact (brute force) | | 1.000 | 108.8 ms | 9.3 |

Larger `refine_factor` helps more than larger `nprobes`; recall flattens near 0.81 on this index.

**Index build sweep** (`results/glove-200-cosine/build_sweep.csv`, k=10):

| partitions / sub-vectors | build time | index size | best tested recall@10 (nprobes 100, refine 100) |
|---|---|---|---|
| 256 / 25 | 26.4 s | 33.5 MB | 0.916 |
| 512 / 25 | 21.1 s | 33.7 MB | 0.895 |
| 1024 / 25 | 25.3 s | 33.4 MB | 0.911 |
| 512 / 50 | 29.7 s | 62.1 MB | 0.936 (0.930 at refine 20, 98 QPS) |
| 512 / 100 | 41.4 s | 119.1 MB | 0.945 (same at refine 20, 67 QPS) |

Sub-vectors have the largest effect on recall. Index builds are not exactly repeatable: the same
configuration differed by about 0.01 recall between runs, so smaller differences are noise.
Recall@10 of 0.95 and 0.99 was not reached in any tested configuration.

**HTTP side experiment** (smoke run, 1,000 queries, k=10): the wrapper added about 0.8 ms (p50) to a ~7.8 ms
engine time. This single run is noisy.

## 9. User manual and reproduction

Each step prints what it did; scripts are safe to re-run. For final implementation we are going to simplify the process. The following commands were used for first tests:

```bash
uv sync
uv run python scripts/download.py           # ~956 MB into ./data
uv run python scripts/inspect_hdf5.py       # writes results/glove-200-cosine/dataset_check.md
uv run python scripts/ingest.py             # creates ./db with table glove_200_cosine
uv run python scripts/build_index.py        # IVF_PQ (512, 25) + BTree
uv run python scripts/exact_check.py        # correctness against the file's ground truth
uv run python scripts/bench.py --nprobes 1 2 5 10 20 50 100 200 --refine 1 5 20 --exact --out bench_sweep.csv  # -> results/glove-200-cosine/
uv run python scripts/build_sweep.py        # leaves the database on the reference index
uv run db 1 443321 4
uv run db 8 1000 10
```

`scripts/bench.py` with no arguments runs the reference configuration (`nprobes=20`, `refine_factor=5`).

**With Docker** (the main path was checked by the team and worked; the HTTP profile below and the Docker
timings are not covered, see section 10). Download the dataset on the host first, then:

```bash
docker compose build
docker compose run --rm bench python scripts/ingest.py
docker compose run --rm bench python scripts/build_index.py
docker compose run --rm bench db 1 443321 4
```

The container is limited to 4 pinned cores and 8 GB RAM with swap off, and mounts `./data` read-only, `./db` and `./results`.

**HTTP side experiment:**

```bash
docker compose --profile http up -d --build lancedb-server
docker compose --profile http run --rm bench-http python -m lancedb_bench.harness
```

Without Docker: `uv sync --extra server`, then `uv run uvicorn lancedb_bench.server:app --port 8000` and, in another
terminal, `uv run python -m lancedb_bench.harness`.

## 10. Self-evaluation

What worked: ingest and indexing of 1.19M vectors is fast (about 21 s for the reference index) on a laptop; exact
search matches the dataset's ground truth; even the slowest tested approximate setting (87 QPS) is about 9 times faster than brute force (9.3 QPS).

Shortcomings:

- Recall is modest on this dataset. The default-size index (25 sub-vectors) does not reach 0.90 recall@10 at
  `nprobes=20`; reaching 0.93 or more needed 50 or 100 sub-vectors, which cost more build time, disk and latency.
  The CLI still uses the reference index.
- The measurements were taken on macOS on battery, warm, with unpinned threads, one run per setting, and without a
  cold-cache run. Noise of about 0.01 recall exists between index rebuilds.
- Peak memory is the benchmark process's RSS (`ru_maxrss`), not a cgroup measurement.
- All reported numbers were measured natively, not in Docker. The Docker setup was checked to build and run, but its
  timings (with the 4-core, 8 GB limits) were not recorded.
- K-means, range search, filtered search and goals 2-7 are not implemented.

Future work: repeat the measurements on Linux with pinned cores and cold-cache runs, run the full recall versus
QPS comparison at 0.90, 0.95 and 0.99 recall@10, test larger `refine_factor` and more sub-vectors, and implement the
remaining goals once they are defined.
