# Advanced Database Systems 2026: LanceDB benchmark

Group 07: Zuzanna Jarlaczyńska, Tomasz Strycharz. Course: Advanced Database Systems 2026.

We benchmark vector search in **LanceDB** on four datasets shared by all groups: `cohere-small-100k`,
`nytimes-256-angular`, `glove-200-angular` and `ccnews-nomic-768-normalized`. As agreed in class, the database runs in one
container and the client with the `db load | exec | clean | test` commands runs in another. We use **Podman**.

**New here?** Go to [section 4](#4-installation-and-setup) to install and run it on your own computer. The commands are explained
in [section 6](#6-goals-and-queries) and the results are in [section 8](#8-results).

**Contents**

1. [Choice of technology](#1-choice-of-technology)
2. [Architecture](#2-architecture)
3. [Prerequisites](#3-prerequisites)
4. [Installation and setup](#4-installation-and-setup)
5. [Design and implementation](#5-design-and-implementation)
6. [Goals and queries](#6-goals-and-queries)
7. [Roles](#7-roles)
8. [Results](#8-results)
9. [User manual and reproduction](#9-user-manual-and-reproduction)
10. [Self-evaluation](#10-self-evaluation)

## 1. Choice of technology

We used **LanceDB** `0.42.1`, an open-source (Apache 2.0) vector database built on the Lance file format and Apache Arrow.
It is embedded, like SQLite: it runs inside our own process and keeps its tables in a folder, so there is no database server
to install.

**Why LanceDB?** No other group had taken it yet, and its documentation looked good. Benchmarks we read before starting also
reported it as a good choice for machines with limited resources, which we assumed we may get. Our own
results agree only partly: with these limits it stayed usable on the three smaller datasets, but it became 14–24 times slower on
`ccnews`, whose table does not fit in the file cache (section 8.7).

How we use it:

- **Schema.** There is no SQL `CREATE TABLE`. The table is defined in code as two columns, `id` (`int64`) and `vector`
  (a fixed-size list of `float32`).
- **No index.** The groups agreed that a database which can search without an index uses none. LanceDB can, so every query
  scans the whole table. The results are exact, and the price is speed.
- **Storage.** The table is a folder, `vectors.lance/`. Every write creates a new version and keeps the old files, so after
  loading we call `optimize(cleanup_older_than=0)` to keep only the current data.
- **One table.** All datasets use the table `vectors`, one dataset at a time. The name of the loaded dataset is written to
  `loaded_dataset.txt`. All datasets use cosine distance.
- **Old CPU on the course server.** The standard `lancedb` package needs AVX2 instructions, which the server's processor
  (Intel Xeon E5-2609 v2) does not have, so it crashes with `Illegal instruction`
  ([lancedb#3324](https://github.com/lancedb/lancedb/issues/3324)). On x86-64 Linux we install **`lancedb-compat==0.42.1`**
  instead: the same release with the same Python module, built without AVX2.

## 2. Architecture

```
 db container                                          benchmark container (client)
 +---------------------------------------+  HTTP :8000  +----------------------------------------+
 | /data: datasets.                      | <----------- | db load | exec | clean | test          |
 | /db: LanceDB directory                |  /load /clean| /data:ro   datasets, test plans        |
 | Stateless FastAPI wrapper (server.py) |  /goal/{n}   | /workspace/queries:ro  inputs          |
 | embedded LanceDB, no index            |  /search     | /results: test_<ds>_<profile>_<t>.csv  |
 | cgroup CPU meter (measure.py)         | -----------> | times every step, no lancedb           |
 +---------------------------------------+              +----------------------------------------+
```

- The **db container** (service `db`) holds LanceDB behind a small FastAPI server. It loads a dataset (`/load`), runs the
  queries (`/goal/{n}` for 2-12, `/search` for query 1), removes the table (`/clean`) and measures CPU time
  (`/measure/start|stop`). `/health` reports whether it is running and what limits it has.
- The **client container** (service `benchmark`) has no database in it. It reads the input files and the test plan, sends
  the vectors over HTTP, times each step and writes the results CSV.

We test with two sets of limits on the db container:

| Test set | Compose files | Limits |
|---|---|---|
| 1, unrestricted | `compose.yaml` | none (the server has 16 vCPUs and 62 GiB RAM) |
| 2, limited (`LIMITED=1`) | plus `compose.limited.yaml` | 1 CPU core and 2 GiB RAM |

The server's rootless Podman can limit memory but not CPU, so in Test Set 2 the memory limit is set by Podman
(`mem_limit: 2g`) and the CPU is limited by running the server with `taskset -c 0` (one core).

## 3. Prerequisites

| What | Details |
|---|---|
| System | Linux or macOS. We tested the code on the course server (Rocky Linux) and on macOS |
| Software | Git, **Podman** 4.7 or newer and a compose tool (`podman-compose` or `docker-compose`). Python, LanceDB and all libraries are installed inside the containers |
| Memory | we ran `cohere` locally in a virtual machine with 4 CPUs and 8 GB; the limited tests give the database only 2 GiB |
| Disk | about 4 GB for `cohere` (images, data, database), about 20 GB for all four datasets |
| Internet | to build the images and download the datasets from Hugging Face (no account needed) |

Installing Podman and the compose tool:

```bash
# macOS (Homebrew)
brew install podman podman-compose

# Ubuntu 24.04 / Debian 13
sudo apt install git podman podman-compose

# Fedora (on Rocky Linux / RHEL first run: sudo dnf install epel-release)
sudo dnf install git podman podman-compose
```

Check that both parts are found: `podman --version` and `podman compose version`.

## 4. Installation and setup

There are two ways to set it up: on your own computer (4.1), where the datasets have to be downloaded, or on the course server
(4.2), where they are already in `~/ADB`. Run all commands from the repository folder.

### 4.1 On your own computer

We use `cohere`, the smallest dataset (about 1 GB), so that everything can be checked quickly. The other three datasets work the
same way (see [Testing the other datasets](#testing-the-other-datasets)).

**Step 1. Start Podman (macOS only).** Containers on macOS run in a virtual machine:

```bash
podman machine init --cpus 4 --memory 8192 --disk-size 100     # only the first time
podman machine start
```

**Step 2. Get the code.** The GitLab repository needs an AGH account with access to the project and an access token (see
below). The GitHub copy is public and needs no login:

```bash
git clone https://gitlab.kis.agh.edu.pl/ads-2026/07-tomasz-strycharz-zuzanna-jarlaczynska.git lancedb-benchmark
# or: git clone https://github.com/Zuzaj/adv-db-sys-lance-db-benchmark-project.git lancedb-benchmark
cd lancedb-benchmark
mkdir -p data lancedb_data
export PATH="$PWD:$PATH"        # makes the db command available in this terminal
```

The `db` command is a script in the repository folder. In every new terminal, go to this folder and run the `export PATH` line
again.

*Access token for GitLab.* When `git clone` asks for a password, GitLab expects a personal access token, because AGH accounts log
in through SSO. To create one:

1. Log in to <https://gitlab.kis.agh.edu.pl>, click your avatar and choose **Edit profile**. In the menu on the left
   open **Access** > **Personal access tokens**.
2. Click **Generate token** and create a token with a name, an expiry date and the scope `read_repository` (enough for cloning).
3. Copy the token right away, because GitLab shows it only once.
4. Run `git clone`. As the username enter the **name of the token** (not your account name), and as the password paste the token.

Keep the token private: do not write it in the clone address or save it on the shared server.

**Step 3. Build the two images** (a few minutes the first time):

```bash
podman compose -p lancedb07 build
```

**Step 4. Download the dataset** into `data/`, together with its test plan and query inputs:

```bash
DATASET=cohere-small-100k podman compose -p lancedb07 --profile download run --rm download
```

For the other datasets use `nytimes-256-angular`, `glove-200-angular`, `ccnews-nomic-768-normalized` or `all`. Files that are
already there are not downloaded again. The downloaded test plan lists all 12 queries.

**Step 5. Load the data and run a first query.** `db` starts the database container by itself:

```bash
db load cohere
db exec 2 data/cohere-small-100k/inputs/vector.csv 3
```

The first command should end with
`loaded: cohere-small-100k (100000 vectors, dimension 768, 293.16 MB on disk)`. The second prints three lines, each one a
vector of 768 numbers. Messages such as `Executing external compose provider` are normal.

**Step 6. Stop:**

```bash
db clean                              # empty the database
podman compose -p lancedb07 down        # stop the containers
```

To run the measurements, continue with [section 9](#9-user-manual-and-reproduction).

### 4.2 On the course server

Podman, the datasets (`~/ADB`) and our code are already there, so there is no need to clone the repository. Go to the existing
folder and build the images:

```bash
cd ~/07-tomasz-strycharz-zuzanna-jarlaczynska
git pull --ff-only                      # optional: get the newest version (asks for the access token, see 4.1, step 2)
export DATA_HOST=~/ADB                  # folder with the datasets
export PATH="$PWD:$PATH"                # makes the db command available in this terminal
podman compose -p lancedb07 build
db load cohere
db exec 2 ~/ADB/cohere-small-100k/inputs/vector.csv 3
db clean
```

The database folder `lancedb_data/` already exists there. Only if it is missing (for example after `scripts/clean.sh`, which deletes
it), create it with `mkdir -p lancedb_data`.

The server is shared: `-p lancedb07` keeps our containers separate from those of other groups.

**If you want your own copy on the server,** clone it into a new folder (with the access token from 4.1, step 2) and give it its
own project name, so that `db` does not use the containers of the original folder:

```bash
podman compose -p lancedb07 down        # in the original folder: both copies use port 8000, so only one can run at a time
cd ~
git clone https://gitlab.kis.agh.edu.pl/ads-2026/07-tomasz-strycharz-zuzanna-jarlaczynska.git lancedb-copy
cd lancedb-copy
mkdir -p lancedb_data
export DATA_HOST=~/ADB COMPOSE_PROJECT_NAME=lancedb-copy PATH="$PWD:$PATH"
podman compose -p lancedb-copy build
db load cohere
```

In the other commands of this README, replace `-p lancedb07` with `-p lancedb-copy`. When you are finished, run
`podman compose -p lancedb-copy down` before using the original folder again. Both folders build images with the same names, so
if you changed the code in the copy, rebuild the images in the original folder too.

### 4.3 Settings and common problems

`db` works without any settings. These variables change its behaviour:

| Variable | Default | Meaning |
|---|---|---|
| `DATA_HOST` | `~/ADB` if it exists, otherwise `./data` | folder with the datasets (plain `podman compose` commands always default to `./data`) |
| `LIMITED` | `0` | `1` runs the database with 1 core and 2 GiB RAM |
| `COMPOSE_PROJECT_NAME` | `lancedb07` | prefix of the container names; if you change it, use the same name after `-p` |
| `LOAD_BATCH_ROWS` | `50000` (`10000` when limited) | rows loaded at once |
| `LANCEDB_FROM_SOURCE` | `0` | `1` compiles LanceDB while building the images (slow, see below) |

| Problem | Solution |
|---|---|
| `db: command not found` | run `export PATH="$PWD:$PATH"` in the repository folder (needed in every new terminal) |
| `Cannot connect to Podman` (macOS) | the virtual machine is not running: `podman machine start` |
| `podman compose` finds no compose provider | install `podman-compose` (section 3) |
| `already running without a memory limit` or `running with a memory limit` | the container has the other limits: `podman compose -p lancedb07 down`, then repeat |
| `no test plan` or a missing CSV file | the dataset is not in the data folder: repeat step 4 with its full name |
| `... is outside ..., the container cannot read it` | input files must be inside the data folder (`data/`, or `~/ADB` on the server) |
| Port 8000 is already in use | stop the other program, or change `127.0.0.1:8000:8000` in `compose.yaml` |
| `Illegal instruction` while building | very old CPU: build with `LANCEDB_FROM_SOURCE=1 podman compose -p lancedb07 build`. It should not be needed, because on x86-64 Linux we already install `lancedb-compat`, which works without AVX2 |

### Datasets

| File | Content |
|---|---|
| `train.csv` | `id,"[v0,v1,...]"`, one vector per row, ids are 0-based row positions |
| `test.csv` | same format, the query vectors |
| `ground_truth.csv` | `query_id,rank,neighbor_id,distance`, the true neighbors of each query |
| `test_plan.txt`, `inputs/{vector,pair,set}.csv` | the test plan (queries and parameters) and the input vectors |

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

### Process, step by step

1. **Prototype (early November 2026).** One container with LanceDB, scripts to download and load the data, and an
   approximate IVF_PQ index. We tried different index parameters on `glove-200-angular`.
2. **Two containers (mid November).** We put the database behind a FastAPI server and moved the benchmark into a separate
   client, so that an embedded database is measured the same way as a server database.
3. **Queries and measurements (19 November to 3 December).** We wrote the queries, the latency and CPU measurements and an
   end-to-end test on small synthetic data.
4. **Exact results (5 December).** We stopped using the index for searches. With IVF_PQ, a range search in LanceDB 0.40.0
   returned far too few rows (1 instead of 43 on `glove-200-angular`).
5. **Common interface (14 December).** We aligned the queries and commands with what the groups agreed, removed the index
   completely and kept only Podman.
6. **Course server (14–17 December).** LanceDB crashed on the server's old CPU. We tried building it from source and then
   switched to `lancedb-compat`. We added shared query inputs, test plans and the `db` script, and ran all 12 queries.
7. **Final measurement rules (19–27 December).** We added the disk size, the choice of queries in `db test` and the limited
   test set.
8. **Final runs (28–29 December).** Both test sets on all four datasets (section 8), then clean-up and local setup
   instructions.

### Datasets and query files on Hugging Face

Zuzanna prepared the datasets for all groups and published them on Hugging Face:
[zuzaj/ADB](https://huggingface.co/datasets/zuzaj/ADB). The same data is on the course server in `~/ADB`.

**Datasets.** The original files came from different places and in different formats (HDF5 and Parquet), so they were converted
to one CSV layout that every group can load:

| Dataset | Source | Original format |
|---|---|---|
| `glove-200-angular` | [ANN-Benchmarks](https://ann-benchmarks.com/glove-200-angular.hdf5) | HDF5 |
| `ccnews-nomic-768-normalized` | [VIBE](https://huggingface.co/datasets/vector-index-bench/vibe) | HDF5 |
| `nytimes-256-angular` | [open-vdb](https://huggingface.co/datasets/open-vdb/nytimes-256-angular), originally ANN-Benchmarks | Parquet |
| `cohere-small-100k` | [VectorDBBench](https://github.com/zilliztech/VectorDBBench) (Zilliz) | Parquet |

- The vectors and the neighbor ids are the same as in the sources. Numbers are written with 9 significant digits, which is
  enough to get exactly the same `float32` values back.
- Every id is the 0-based row position, so the ids in `ground_truth.csv` match the rows of `train.csv`.
- To find the right metric, 20 test queries per dataset were searched exactly with cosine, inner product and L2. Only cosine gave
  the provided ground truth on all four datasets, so all groups use cosine.

**Query files.** Each dataset folder also has the input vectors (`inputs/`) and a test plan (`test_plan.txt`), so that all groups run
the same queries with the same parameters. Section 6 explains how they were chosen. The test plans differ in one way:

| Where | Queries in `test_plan.txt`, run by `db test cohere` |
|---|---|
| Course server (`~/ADB`) | only the measured ones: 1, 2, 4, 8, 11 |
| Hugging Face (and `queries/` in this repository) | all 12, with their parameters |

We left all 12 queries on Hugging Face on purpose: anyone who wants to test other queries in the future already has the inputs and
parameters for them. This means that with the downloaded data `db test cohere` runs all 12 queries, and only queries 1, 2, 4, 8
and 11 are compared with section 8. To run only some of them, choose them yourself, for example
`db test cohere --queries 1,2,4,8,11`.

### Schema (DDL as code in `scripts/ddl.py`)

Every dataset is loaded into the single table `vectors` with two columns:

| Column | Type | Meaning |
|---|---|---|
| `id` | `int64` | 0-based row position in `train.csv`; matches IDs in `ground_truth.csv` |
| `vector` | `fixed_size_list<float32>[d]` | Float32 embedding, with dimension `d` taken from the dataset |

- `scripts/ddl.py`: part 1 creates the Arrow schema and an empty table; part 2 compacts the table after loading and checks that
  there is no index.
- `scripts/ingest.py`: streams `train.csv` with `pyarrow.csv.open_csv` in 50 000-row batches (never the whole file in RAM), checks that ids are row positions and the dimension is constant, then verifies the row count and a seeded random sample of vectors.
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
| `db test <dataset...\|all>` | measured cycle: `load` -> every query of the dataset's `test_plan.txt` once (outputs not printed) -> `clean`; prints a summary table and writes `results/test_<dataset>_<profile>_<time>.csv`. Optional: `--queries 2,4` runs only these queries, `--skip-q1` skips query 1, `--plan FILE` uses another plan, `--keep` skips `clean`, `--tag NAME` changes the profile name in the results |

The test plan (`<dataset folder>/test_plan.txt`, shared by all groups) has one query per line, written as the parameters of `db exec`
(paths relative to the dataset folder, `#` starts a comment). Our generated plans are in `queries/<dataset>/test_plan.txt`.

What we measure for each step:

- **Latency (`time_ms`)**: time on the client's clock, one run per step. Reading the input files is not included. Sending the
  request over HTTP and formatting the returned vectors are included.
- **CPU time (`cpu_ms`)**: CPU time used by the db container, added up over all cores, in the same unit as latency. It comes
  from the container's cgroup counter (`cpu.stat`).
- **Disk size (`disk_mb`)**: size of the database folder after loading. The CSV files also contain the size just before `clean`,
  which was the same in all our runs, so section 8 reports only the first value.

The CSV files and the printed summary also contain `cores`, `throughput` and, with `MEASURE_RAM=1`, `ram_peak_mb`. These are
**extra values outside the comparison**, so section 8 does not report them.

CSV columns: `timestamp,profile,dataset,step,query,params,time_ms,cpu_ms,cores,disk_mb,throughput,status,result`.
`profile` is `unrestricted` or `1cpu_2gb`, taken from the container's limits. `result` says how much came back (for example
`50 vectors`) without storing the output.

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
| 1 | `db exec 1 <test.csv> <ground_truth.csv>` | Ground truth check: search every test vector and compare the neighbors with the ground truth. Prints `passed (...)` or `FAILED (...)` with recall@k, ties and the largest distance error. It passes at recall@k >= 0.95 (agreed threshold); exact search gives about 1.0. |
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

### Database queries behind the goals

LanceDB has no SQL statement for these goals: each one is built from three LanceDB calls plus Python logic
(`src/lancedb_bench/goals.py`).

```python
# knn(v, k): exact flat scan, then ordered by (distance, id)                    queries 1, 2, 3, 4, 9, 11, 12
table.search(v).distance_type("cosine").bypass_vector_index().limit(k).select(["id", "_distance"])

# sphere(v, r, r_min): exact range scan, upper bound nudged and post-filtered   queries 5, 6, 7, 8
table.search(v).distance_type("cosine").bypass_vector_index() \
     .distance_range(lower_bound=r_min, upper_bound=r + 1e-6).limit(rows).select(["id", "_distance"])

# rows by id: the stored vectors of a result, and query 10
table.search().where("id IN (...)").select(["id", "vector"]).limit(n)
table.search().where("id >= begin AND id <= end").select(["id", "vector"]).limit(n)
```

```python
# Q4: nearest to a set
best = {}
for v in vectors:
    for i, d in knn(v, k):
        best[i] = min(d, best.get(i, d))
result = sorted(best.items(), key=lambda h: (h[1], h[0]))[:k]

# Q8: statistics per sphere
for v in vectors:
    d = [dist for _, dist in sphere(v, r)]
    print(mean(d), median(d), pstdev(d), pvariance(d))

# Q11: reverse kNN among the m nearest of v
for x, d_xv in knn(v, m):
    others = [d for i, d in knn(stored_vector[x], k + 1) if i != x][:k]
    if len(others) < k or others[k - 1] >= d_xv:
        result.append(x)
```

Q3 and Q6 repeat `knn` / `sphere` for each input vector, Q7 is `sphere` with `r_min`, Q9 is `knn(midpoint, 1)` and Q12 picks the
input whose k-th neighbor is farthest.

**Why query 4 is exact.** We search the k nearest vectors of each input vector separately and merge the lists. This cannot miss
anything: if a stored vector is among the k closest to the whole set, it is also among the k closest to its nearest input vector,
so it is already in one of the lists.

**Why query 11 checks only m candidates.** A complete answer would need one scan for every stored vector, up to 1.18 million scans
on `glove`. We check only the m nearest vectors of V, which takes m + 1 scans (201 for m = 200). Each returned vector is
correct, but vectors outside these m candidates are not found. A larger m finds more.

### Test inputs and parameters

All groups use the same input vectors and parameters. We generated them with `scripts/make_query_inputs.py` (fixed seed 42):

- **Input vectors.** We take rows of `test.csv`, add random noise and normalize them to length 1. The results look like real data
  but are not stored in the database, so no query simply finds its own input at distance 0. `vector.csv` has 1 vector,
  `pair.csv` has 2 and `set.csv` has 5. The vectors in `set.csv` were picked so that each has 10 to 100 neighbors within the
  radius, so queries 6 and 8 never get an empty result.
- **Radii.** We computed them from the exact distances to all vectors in `train.csv`. Queries 5, 6 and 8 use a radius that contains
  the 50 nearest neighbors of `vector.csv`. Query 7 uses the range between its 20th and 60th neighbor. Each dataset needs its own radius,
  because the distances differ a lot: the 50 nearest neighbors are within 0.235 on `cohere` but within 0.754 on `nytimes`.
- **k and m.** They are small fixed numbers, so the output is easy to check. In query 11, k = 100 gives 42 vectors on `nytimes`, 16 on
  `glove` and 10 on `ccnews`, but none on `cohere`, so `cohere` uses k = 2000 (6 vectors).

| Dataset | Q2 | Q4 | Q8 radius | Q11 |
|---|---|---|---|---|
| `cohere` | k = 10 | k = 20 | 0.235341 | k = 2000, m = 200 |
| `nytimes` | k = 10 | k = 20 | 0.754244 | k = 100, m = 200 |
| `glove` | k = 10 | k = 20 | 0.650985 | k = 100, m = 200 |
| `ccnews` | k = 10 | k = 20 | 0.25719 | k = 100, m = 200 |

Ready-made inputs and commands for every dataset are stored in `queries/` ([queries/README.md](queries/README.md)) after generation, they were also published to HuggingFace with datasets so that all team have access to them; `db help` prints the usage.

## 7. Roles

| Area | What it covers | Owner |
|---|---|---|
| Cross-group agreements | Common baseline: CLI, queries, metrics, indexing rule | Zuzanna |
| Datasets | CSV conversion, ground-truth and metric checks, Hugging Face repo and card | Zuzanna |
| Containers | Dockerfile, compose files, limited profile, `db` wrapper | Tomasz |
| Server compatibility | `lancedb-compat` / build from source for the CPU without AVX2 | Zuzanna |
| Schema and loading | DDL, streaming ingest, compaction, load checks | Zuzanna |
| Queries | Queries 1–12 on the database side | Tomasz |
| Server and CLI | HTTP wrapper, client, `db load/exec/clean/test` | Tomasz |
| Query inputs and test plans | Generator, radii and parameters for each dataset | Zuzanna |
| Measurements | Latency, CPU time, disk size, result CSVs | Tomasz |
| Testing | End-to-end test and setup check | Tomasz |
| Benchmark runs | Runs on the course server, both test sets | Tomasz |
| Documentation | README, results analysis, self-evaluation | Zuzanna |

## 8. Results

### 8.1 Environment and test profiles

**In short:** all queries returned exact results. Without limits, one full scan took 0.32–1.23 s depending on the dataset.
With 1 core and 2 GiB, queries were about 1.25–2 times slower on three datasets and 14–24 times slower on `ccnews`, which no
longer fits in the file cache.

All measurements were made on the course server (`isi2adb`):

- **Hardware:** Intel Xeon E5-2609 v2, 2.50 GHz, 16 vCPUs (no AVX or AVX2), 62 GiB RAM.
- **Software:** Rocky Linux, rootless Podman (cgroup v2), Python 3.12, `lancedb-compat==0.42.1`, `pyarrow==26.0.0`.
- **Conditions:** no index, one run per step, warm file cache (the data is loaded just before the queries).
- **Steps:** `load`, query 1 (correctness check), the four performance queries (2, 4, 8, 11) and `clean`.

| Profile | Dates (UTC) | CPU limit | RAM limit | `LOAD_BATCH_ROWS` | Total wall time (4 datasets) | CSVs |
| --- | --- | --- | --- | ---: | ---: | --- |
| **Test Set 1 (`unrestricted`)** | 2026-12-28 | Unrestricted (16 host vCPUs) | Unrestricted (62 GiB host) | 50 000 | 4h 25m | `results/test_*_unrestricted_*.csv` |
| **Test Set 2 (`1cpu_2gb`)** | 2026-12-28 – 29 | 1 core (`taskset -c 0`) | 2 GiB (`mem_limit: 2g`) | 10 000 | 11h 44m | `results/test_*_1cpu_2gb_*.csv` |

**Notes on Test Set 2**

- **CPU and memory limits.** We checked inside the running container that the memory limit was 2 147 483 648 bytes and that
  the server process could use only core 0.
- **Smaller load batches.** Loading `ccnews` in batches of 50 000 rows reached the 2 GiB limit, so this test set uses
  10 000 rows (`LOAD_BATCH_ROWS`). The table on disk is the same size, so `disk_mb` and the query results do not depend on it.

### 8.2 Disk usage (`disk_mb`)

The size of the database folder in MiB (1024² bytes), measured after `load`.

| Dataset | Vectors | Dim | Raw float32 payload | `disk_mb` (Set 1 / Set 2) | Overhead vs. raw float32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `cohere-small-100k` | 100 000 | 768 | 292.97 MiB | 293.16 / 293.16 MiB | +0.06% |
| `nytimes-256-angular` | 290 000 | 256 | 283.20 MiB | 283.81 / 283.81 MiB | +0.22% |
| `glove-200-angular` | 1 183 514 | 200 | 902.95 MiB | 905.69 / 905.70 MiB | +0.30% |
| `ccnews-nomic-768-normalized` | 495 328 | 768 | 1 451.16 MiB | 1 452.23 / 1 452.23 MiB | +0.07% |

The table takes almost the same space as the raw `float32` numbers (at most 0.3% more).

### 8.3 Test Set 1 (`unrestricted`)

All 28 steps finished with `status=ok`. Times are in milliseconds.

#### `cohere-small-100k` (100 000 × 768)

| Step | Params | `time_ms` | `cpu_ms` | `disk_mb` | Outcome |
| --- | --- | ---: | ---: | ---: | --- |
| `load` | `train.csv` | 27 646.6 | 30 450.1 | 293.16 | `ok` |
| `Q1` | `test.csv ground_truth.csv` | 320 966.4 | 757 668.8 | — | `1 000 / 1 000` exact |
| `Q2` | `inputs/vector.csv 10` | 321.3 | 709.2 | — | 10 vectors |
| `Q4` | `inputs/set.csv 20` | 1 549.1 | 3 959.5 | — | 20 vectors |
| `Q8` | `inputs/set.csv 0.235341` | 1 552.2 | 3 658.4 | — | 5 stat lines |
| `Q11` | `2000 inputs/vector.csv 200` | 65 283.2 | 155 665.8 | — | 6 vectors |
| `clean` | — | 44.5 | 44.0 | — | `ok` |

#### `nytimes-256-angular` (290 000 × 256)

| Step | Params | `time_ms` | `cpu_ms` | `disk_mb` | Outcome |
| --- | --- | ---: | ---: | ---: | --- |
| `load` | `train.csv` | 26 494.5 | 29 769.8 | 283.81 | `ok` |
| `Q1` | `test.csv ground_truth.csv` | 4 295 688.2 | 7 843 012.9 | — | `9 991 / 9 991` exact (9 undef.) |
| `Q2` | `inputs/vector.csv 10` | 404.2 | 772.6 | — | 10 vectors |
| `Q4` | `inputs/set.csv 20` | 2 044.4 | 3 965.4 | — | 20 vectors |
| `Q8` | `inputs/set.csv 0.754244` | 1 986.8 | 3 822.4 | — | 5 stat lines |
| `Q11` | `100 inputs/vector.csv 200` | 80 453.1 | 153 009.1 | — | 42 vectors |
| `clean` | — | 44.4 | 82.9 | — | `ok` |

#### `glove-200-angular` (1 183 514 × 200)

| Step | Params | `time_ms` | `cpu_ms` | `disk_mb` | Outcome |
| --- | --- | ---: | ---: | ---: | --- |
| `load` | `train.csv` | 76 875.8 | 83 325.9 | 905.69 | `ok` |
| `Q1` | `test.csv ground_truth.csv` | 9 225 685.5 | 20 757 800.8 | — | `10 000 / 10 000` exact |
| `Q2` | `inputs/vector.csv 10` | 936.8 | 2 032.2 | — | 10 vectors |
| `Q4` | `inputs/set.csv 20` | 4 838.6 | 10 671.9 | — | 20 vectors |
| `Q8` | `inputs/set.csv 0.650985` | 4 554.0 | 10 405.9 | — | 5 stat lines |
| `Q11` | `100 inputs/vector.csv 200` | 181 666.1 | 415 602.0 | — | 16 vectors |
| `clean` | — | 128.3 | 125.5 | — | `ok` |

#### `ccnews-nomic-768-normalized` (495 328 × 768)

| Step | Params | `time_ms` | `cpu_ms` | `disk_mb` | Outcome |
| --- | --- | ---: | ---: | ---: | --- |
| `load` | `train.csv` | 127 529.6 | 138 808.8 | 1 452.23 | `ok` |
| `Q1` | `test.csv ground_truth.csv` | 1 202 470.1 | 3 597 895.8 | — | `1 000 / 1 000` exact |
| `Q2` | `inputs/vector.csv 10` | 1 234.2 | 3 629.1 | — | 10 vectors |
| `Q4` | `inputs/set.csv 20` | 5 940.3 | 17 839.1 | — | 20 vectors |
| `Q8` | `inputs/set.csv 0.25719` | 5 999.3 | 18 057.1 | — | 5 stat lines |
| `Q11` | `100 inputs/vector.csv 200` | 242 901.9 | 726 153.5 | — | 10 vectors |
| `clean` | — | 177.2 | 175.4 | — | `ok` |

### 8.4 Test Set 2 (`1cpu_2gb`)

All 28 steps finished with `status=ok`.

#### `cohere-small-100k` (100 000 × 768)

| Step | Params | `time_ms` | `cpu_ms` | `disk_mb` | Outcome |
| --- | --- | ---: | ---: | ---: | --- |
| `load` | `train.csv` | 25 219.8 | 25 686.0 | 293.16 | `ok` |
| `Q1` | `test.csv ground_truth.csv` | 645 778.8 | 654 522.7 | — | `1 000 / 1 000` exact |
| `Q2` | `inputs/vector.csv 10` | 627.8 | 619.5 | — | 10 vectors |
| `Q4` | `inputs/set.csv 20` | 3 057.9 | 3 019.8 | — | 20 vectors |
| `Q8` | `inputs/set.csv 0.235341` | 2 986.1 | 3 124.8 | — | 5 stat lines |
| `Q11` | `2000 inputs/vector.csv 200` | 130 473.1 | 133 026.1 | — | 6 vectors |
| `clean` | — | 51.7 | 50.3 | — | `ok` |

#### `nytimes-256-angular` (290 000 × 256)

| Step | Params | `time_ms` | `cpu_ms` | `disk_mb` | Outcome |
| --- | --- | ---: | ---: | ---: | --- |
| `load` | `train.csv` | 26 859.0 | 27 250.7 | 283.81 | `ok` |
| `Q1` | `test.csv ground_truth.csv` | 6 043 854.0 | 6 059 587.8 | — | `9 991 / 9 991` exact (9 undef.) |
| `Q2` | `inputs/vector.csv 10` | 592.6 | 584.7 | — | 10 vectors |
| `Q4` | `inputs/set.csv 20` | 2 765.7 | 2 729.7 | — | 20 vectors |
| `Q8` | `inputs/set.csv 0.754244` | 2 719.0 | 2 864.9 | — | 5 stat lines |
| `Q11` | `100 inputs/vector.csv 200` | 115 082.2 | 117 114.7 | — | 42 vectors |
| `clean` | — | 48.4 | 47.4 | — | `ok` |

#### `glove-200-angular` (1 183 514 × 200)

| Step | Params | `time_ms` | `cpu_ms` | `disk_mb` | Outcome |
| --- | --- | ---: | ---: | ---: | --- |
| `load` | `train.csv` | 78 534.3 | 79 930.0 | 905.70 | `ok` |
| `Q1` | `test.csv ground_truth.csv` | 11 515 505.8 | 11 570 120.8 | — | `10 000 / 10 000` exact |
| `Q2` | `inputs/vector.csv 10` | 1 528.4 | 1 097.1 | — | 10 vectors |
| `Q4` | `inputs/set.csv 20` | 6 708.3 | 5 946.0 | — | 20 vectors |
| `Q8` | `inputs/set.csv 0.650985` | 5 819.9 | 5 765.6 | — | 5 stat lines |
| `Q11` | `100 inputs/vector.csv 200` | 232 346.5 | 236 461.5 | — | 16 vectors |
| `clean` | — | 341.0 | 131.2 | — | `ok` |

#### `ccnews-nomic-768-normalized` (495 328 × 768)

| Step | Params | `time_ms` | `cpu_ms` | `disk_mb` | Outcome |
| --- | --- | ---: | ---: | ---: | --- |
| `load` | `train.csv` | 114 445.3 | 116 712.3 | 1 452.23 | `ok` |
| `Q1` | `test.csv ground_truth.csv` | 17 194 910.0 | 4 470 038.5 | — | `1 000 / 1 000` exact |
| `Q2` | `inputs/vector.csv 10` | 25 113.9 | 4 888.6 | — | 10 vectors |
| `Q4` | `inputs/set.csv 20` | 81 627.4 | 23 251.3 | — | 20 vectors |
| `Q8` | `inputs/set.csv 0.25719` | 81 608.9 | 22 899.9 | — | 5 stat lines |
| `Q11` | `100 inputs/vector.csv 200` | 5 915 009.9 | 1 038 876.8 | — | 10 vectors |
| `clean` | — | 202.0 | 198.1 | — | `ok` |

#### Query 1: correctness check (both test sets)

| Dataset | Test queries | Exact matches | Recall@k | Ties | Max dist err |
| --- | ---: | ---: | --- | ---: | ---: |
| `cohere-small-100k` | 1 000 | 1 000 / 1 000 | 0.999998 / 0.999997 (`k=1000`) | 2 / 3 | `6.7e-07` |
| `nytimes-256-angular` | 10 000 (9 undef.) | 9 991 / 9 991 | 0.999865 (`k=1000`) | 1 345 | `8.9e-07` |
| `glove-200-angular` | 10 000 | 10 000 / 10 000 | 0.999999 (`k=100`) | 1 | `3.3e-07` |
| `ccnews-nomic-768-normalized` | 1 000 | 1 000 / 1 000 | 0.999960 (`k=100`) | 4 | `3.6e-07` |

The 9 `undefined` queries on `nytimes` are zero vectors, for which cosine distance does not exist. On `cohere` the two test
sets differ by one tie at position 1000; both still match all 1 000 queries.

### 8.5 Comparison: Test Set 2 (`1cpu_2gb`) vs. Test Set 1 (`unrestricted`)

Each cell shows how many times longer the step took in Test Set 2, and in brackets the change in CPU time.

| Step | `cohere-small-100k` | `nytimes-256-angular` | `glove-200-angular` | `ccnews-nomic-768-normalized` |
| --- | --- | --- | --- | --- |
| `load` | **0.91×** (`-15.6%` CPU) | **1.01×** (`-8.5%` CPU) | **1.02×** (`-4.1%` CPU) | **0.90×** (`-15.9%` CPU) |
| `Q1` | **2.01×** (`-13.6%` CPU) | **1.41×** (`-22.7%` CPU) | **1.25×** (`-44.3%` CPU) | **14.30×** (`+24.2%` CPU) |
| `Q2` | **1.95×** (`-12.6%` CPU) | **1.47×** (`-24.3%` CPU) | **1.63×** (`-46.0%` CPU) | **20.35×** (`+34.7%` CPU) |
| `Q4` | **1.97×** (`-23.7%` CPU) | **1.35×** (`-31.2%` CPU) | **1.39×** (`-44.3%` CPU) | **13.74×** (`+30.3%` CPU) |
| `Q8` | **1.92×** (`-14.6%` CPU) | **1.37×** (`-25.0%` CPU) | **1.28×** (`-44.6%` CPU) | **13.60×** (`+26.8%` CPU) |
| `Q11` | **2.00×** (`-14.5%` CPU) | **1.43×** (`-23.5%` CPU) | **1.28×** (`-43.1%` CPU) | **24.35×** (`+43.1%` CPU) |
| **Total wall** | `7.0 → 13.5 min` (**1.94×**) | `73.5 → 103.2 min` (**1.40×**) | `158.2 → 197.3 min` (**1.25×**) | `26.4 → 390.2 min` (**14.76×**) |

### 8.6 Remaining queries baseline (`Q3, Q5, Q6, Q7, Q9, Q10, Q12`, unrestricted)

The other seven queries are not part of the performance comparison. We ran them on the same server without limits on
14–15 December (files in `results/initial_runs/`). Each cell shows latency, CPU time in brackets and what was returned.

| Query | `cohere-small-100k` | `nytimes-256-angular` | `glove-200-angular` | `ccnews-nomic-768-normalized` |
| --- | --- | --- | --- | --- |
| `Q3` (batch kNN, k=10) | 1 564.8 ms (3 631.0) — 50 vecs | 1 904.0 ms (3 681.8) — 50 vecs | 5 416.4 ms (11 313.4) — 50 vecs | 6 445.0 ms (18 523.6) — 50 vecs |
| `Q5` (sphere) | 380.9 ms (812.3) — 50 vecs | 435.2 ms (969.4) — 50 vecs | 1 130.7 ms (2 271.6) — 50 vecs | 1 224.4 ms (3 491.9) — 50 vecs |
| `Q6` (batch sphere) | 1 781.1 ms (3 789.8) — `28,92,93,12,95` (320) | 1 992.4 ms (3 777.4) — `23,72,37,78,91` (301) | 5 504.2 ms (11 389.6) — `27,42,91,62,43` (265) | 6 828.8 ms (19 065.4) — `78,44,19,85,90` (316) |
| `Q7` (donut) | 337.5 ms (791.6) — 41 vecs | 408.5 ms (781.1) — 40 vecs | 1 129.1 ms (2 291.6) — 40 vecs | 1 189.1 ms (3 564.0) — 40 vecs |
| `Q9` (midpoint) | 300.8 ms (713.3) — 1 vec | 380.4 ms (744.8) — 1 vec | 1 104.0 ms (2 280.5) — 1 vec | 1 215.2 ms (3 740.8) — 1 vec |
| `Q10` (id range 100..109) | 19.1 ms (19.9) — 10 vecs | 11.8 ms (12.7) — 10 vecs | 14.6 ms (17.1) — 10 vecs | 20.5 ms (20.9) — 10 vecs |
| `Q12` (outlier) | 1 533.4 ms (3 731.7) — 1 vec | 1 858.8 ms (3 603.4) — 1 vec | 5 344.4 ms (11 206.1) — 1 vec | 6 376.3 ms (18 381.1) — 1 vec |

### 8.7 Key observations

1. **`ccnews` is much slower with 2 GiB RAM (14–24 times).** The other tables (284–906 MB) are small enough to stay in the
   file cache, so their queries are only 1.25–2 times slower. The `ccnews` table is 1 452 MB, which is more than the memory
   left for the cache, so each scan has to read from disk again. CPU time there is much lower than latency, which means the
   database is mostly waiting.
2. **One core used less CPU time on the three smaller datasets.** Total CPU time fell by 13–24% on `cohere`, 23–31% on
   `nytimes` and 43–46% on `glove`. The reason is most likely that the threads spend time coordinating with each other when all 16 vCPUs are
   available. 
3. **Query time follows the number of scans.** Queries 2, 5, 7 and 9 scan the table once (0.32–1.23 s without limits).
   Queries 3, 4, 6, 8 and 12 have 5 input vectors and take about 5 times as long. Query 11 makes 201 scans and takes about
   200 times as long. Query 10 only looks up ids and takes 12–21 ms.
4. **Loading hardly depends on the CPU limit (0.90–1.02 times).** It runs mostly on one core anyway. On the two 768-dimension
   datasets it was about 10% faster in Test Set 2, which also used smaller batches.
5. **Small measurement noise.** With one core, CPU time is sometimes a few percent higher than latency, because the
   container's health check (every 5 s) is counted too.

### 8.8 Example run (local)

Recorded locally (not using server) on a laptop (Apple M3, 8 cores, 16 GiB RAM, macOS 27.2, `lancedb==0.42.1`) on `cohere-small-100k`. It shows what the
commands print (without Podman logs); do not compare the timings with the server results above.

**Single commands** (29 December 2026, without containers, see section 9.4). Long vectors are cut with `...`:

```text
$ db load cohere
loaded: cohere-small-100k (100000 vectors, dimension 768, 293.16 MB on disk)

$ db exec 2 queries/cohere-small-100k/inputs/vector.csv 3
0.10507875,-0.04852348,-0.06794018,0.05302355,-0.25351334,0.15994263,0.44155544,-0.2854800...
-0.14663064,0.057782996,-0.13480793,0.11091374,0.012785673,-0.13269792,0.39521736,-0.27887...
0.1178256,-0.29081774,0.36633393,0.05926976,-0.15248108,0.141467,0.5116004,-0.30857155,0.1...

$ db exec 8 queries/cohere-small-100k/inputs/set.csv 0.235341        # first 4 of 5 lines
0.22243810551507132,0.22751405835151672,0.018170453617943012,0.00033016538468181835
0.2265273701885472,0.22961100935935974,0.009342744273357845,8.728687055736082e-05
0.22306804567255,0.22686952352523804,0.011740929146908368,0.00013784941723272244
0.22181824843088785,0.2270488739013672,0.018909248425524137,0.000357559676018187

$ db exec 10 100 101
0.19251473,-0.1748615,-0.3659668,0.39003435,0.24575806,0.018477347,0.2668462,-0.28850925,0...
0.184779,-0.10444553,0.22811303,0.119456924,-0.43883574,0.19625972,0.2987483,-0.3613031,0....

$ db clean
dropped table vectors (293.16 MB before clean)
```

**The whole measured cycle** (30 December 2026, in the containers, Podman virtual machine with 4 CPUs and 8 GB, data from Hugging
Face, so all 12 queries). The progress messages, the extra columns (section 6) and the `params` column are removed:

```text
zuzannajarlaczynska@zuzanna lancedb-benchmark % db test cohere
>>>> Executing external compose provider "/usr/local/bin/docker-compose". Please see podman-compose(1) for how to disable this message. <<<<

[+] run 2/2
 ✔ Container lancedb07-db-1                       Healthy                                                                                                                                                                                                                                                                                                                                            0.0s
 ✔ Container lancedb07-benchmark-run-df3921c346ba Created                                                                                                                                                                                                                                                                                                                                            0.0s
===== db test cohere-small-100k (unrestricted): 12 queries from /data/cohere-small-100k/test_plan.txt =====
load ...
Q1 test.csv ground_truth.csv ...
    ... 100/1000
    ... 200/1000
    ... 300/1000
    ... 400/1000
    ... 500/1000
    ... 600/1000
    ... 700/1000
    ... 800/1000
    ... 900/1000
    ... 1000/1000
Q2 inputs/vector.csv 10 ...
Q3 inputs/set.csv 10 ...
Q4 inputs/set.csv 20 ...
Q5 inputs/vector.csv 0.235341 ...
Q6 inputs/set.csv 0.235341 ...
Q7 inputs/vector.csv 0.227959 0.237492 ...
Q8 inputs/set.csv 0.235341 ...
Q9 inputs/pair.csv ...
Q10 100 109 ...
Q11 2000 inputs/vector.csv 200 ...
Q12 inputs/set.csv 10 ...
clean ...

cohere-small-100k [unrestricted]
step  query       time ms      cpu ms  cores   disk MB     per s  status   result                       params
load             15,451.1    16,588.0   1.07     293.2    6472.0  ok                                    train.csv
exec  1         108,415.6   236,265.7   2.18                 9.2  ok       passed (1000/1000 queries match exactly, recall@1000=0.999999, ties=1, max_dist_err=7.2e-07, undefined=0) test.csv ground_truth.csv
exec  2             149.5       305.1   2.04                      ok       10 vectors                   inputs/vector.csv 10
exec  3             534.7     1,119.0   2.09                      ok       50 vectors                   inputs/set.csv 10
exec  4             474.6     1,087.8   2.29                      ok       20 vectors                   inputs/set.csv 20
exec  5             123.5       239.1   1.94                      ok       50 vectors                   inputs/vector.csv 0.235341
exec  6             570.6     1,140.1    2.0                      ok       counts 28,92,93,12,95; 320 vectors inputs/set.csv 0.235341
exec  7             115.6       244.9   2.12                      ok       41 vectors                   inputs/vector.csv 0.227959 0.237492
exec  8             472.1     1,051.3   2.23                      ok       5 stat lines                 inputs/set.csv 0.235341
exec  9             103.3       206.4    2.0                      ok       1 vector                     inputs/pair.csv
exec  10              9.4         6.3   0.67                      ok       10 vectors                   100 109
exec  11         19,561.3    44,348.5   2.27                      ok       6 vectors                    2000 inputs/vector.csv 200
exec  12            497.3     1,108.8   2.23                      ok       1 vector                     inputs/set.csv 10
clean                21.4         4.6   0.22     293.2            ok                                    
results: /results/test_cohere-small-100k_unrestricted_20261230T075233Z.csv

zuzannajarlaczynska@zuzanna lancedb-benchmark % LIMITED=1 db test cohere                                                                  

>>>> Executing external compose provider "/usr/local/bin/docker-compose". Please see podman-compose(1) for how to disable this message. <<<<

[+] up 2/2
 ✔ Network lancedb07_default Created                                                                                                                                                                                                                                                                                                                                                0.0s
 ✔ Container lancedb07-db-1  Started                                                                                                                                                                                                                                                                                                                                                0.2s
>>>> Executing external compose provider "/usr/local/bin/docker-compose". Please see podman-compose(1) for how to disable this message. <<<<

[+] run 2/2
 ✔ Container lancedb07-db-1                       Healthy                                                                                                                                                                                                                                                                                                                           0.0s
 ✔ Container lancedb07-benchmark-run-5dae1e305ebb Created                                                                                                                                                                                                                                                                                                                           0.0s
===== db test cohere-small-100k (1cpu_2gb): 12 queries from /data/cohere-small-100k/test_plan.txt =====
load ...
Q1 test.csv ground_truth.csv ...
    ... 100/1000
    ... 200/1000
    ... 300/1000
    ... 400/1000
    ... 500/1000
    ... 600/1000
    ... 700/1000
    ... 800/1000
    ... 900/1000
    ... 1000/1000
Q2 inputs/vector.csv 10 ...
Q3 inputs/set.csv 10 ...
Q4 inputs/set.csv 20 ...
Q5 inputs/vector.csv 0.235341 ...
Q6 inputs/set.csv 0.235341 ...
Q7 inputs/vector.csv 0.227959 0.237492 ...
Q8 inputs/set.csv 0.235341 ...
Q9 inputs/pair.csv ...
Q10 100 109 ...
Q11 2000 inputs/vector.csv 200 ...
Q12 inputs/set.csv 10 ...
clean ...

cohere-small-100k [1cpu_2gb]
step  query       time ms      cpu ms  cores   disk MB     per s  status   result                       params
load              8,418.5     8,078.3   0.96     293.2   11878.6  ok                                    train.csv
exec  1         221,588.9   191,143.5   0.86                 4.5  ok       passed (1000/1000 queries match exactly, recall@1000=0.999998, ties=2, max_dist_err=7.2e-07, undefined=0) test.csv ground_truth.csv
exec  2             223.6       191.3   0.86                      ok       10 vectors                   inputs/vector.csv 10
exec  3           1,057.0       903.0   0.85                      ok       50 vectors                   inputs/set.csv 10
exec  4           1,018.5       873.0   0.86                      ok       20 vectors                   inputs/set.csv 20
exec  5             218.5       186.1   0.85                      ok       50 vectors                   inputs/vector.csv 0.235341
exec  6           1,161.2     1,046.6    0.9                      ok       counts 28,92,93,12,95; 320 vectors inputs/set.csv 0.235341
exec  7             232.6       198.9   0.86                      ok       41 vectors                   inputs/vector.csv 0.227959 0.237492
exec  8           1,048.4       899.5   0.86                      ok       5 stat lines                 inputs/set.csv 0.235341
exec  9             207.3       176.6   0.85                      ok       1 vector                     inputs/pair.csv
exec  10              7.0         4.8   0.69                      ok       10 vectors                   100 109
exec  11         44,832.4    39,130.2   0.87                      ok       6 vectors                    2000 inputs/vector.csv 200
exec  12          1,007.3       865.6   0.86                      ok       1 vector                     inputs/set.csv 10
clean                26.8        12.3   0.46     293.2            ok                                    
results: /results/test_cohere-small-100k_1cpu_2gb_20261230T082349Z.csv
zuzannajarlaczynska@zuzanna lancedb-benchmark % podman compose -p lancedb07 exec db python -c "import os; print(os.sched_getaffinity(1), open('/sys/fs/cgroup/memory.max').read())"
>>>> Executing external compose provider "/usr/local/bin/docker-compose". Please see podman-compose(1) for how to disable this message. <<<<

{0} 2147483648
```

## 9. User manual and reproduction

These steps assume the setup from section 4 is done. The only difference between the two places is the data folder:

```bash
D=data            # on your own computer
D=~/ADB           # on the course server (also: export DATA_HOST=~/ADB)
```

### 9.1 Running single queries

Load a dataset once, then run any query on it. These are all 12 queries with our parameters for `cohere`:

```bash
C=$D/cohere-small-100k
db load cohere
db exec 1  $C/test.csv $C/ground_truth.csv            # ground truth check (a few minutes)
db exec 2  $C/inputs/vector.csv 10                    # 10 nearest vectors
db exec 3  $C/inputs/set.csv 10                       # 10 nearest for each of 5 vectors
db exec 4  $C/inputs/set.csv 20                       # 20 nearest to the whole set
db exec 5  $C/inputs/vector.csv 0.235341              # all vectors within a distance
db exec 6  $C/inputs/set.csv 0.235341                 # the same for each of 5 vectors
db exec 7  $C/inputs/vector.csv 0.227959 0.237492     # vectors between two distances
db exec 8  $C/inputs/set.csv 0.235341                 # distance statistics for each of 5 vectors
db exec 9  $C/inputs/pair.csv                         # nearest to the midpoint of 2 vectors
db exec 10 100 109                                    # vectors with ids 100 to 109
db exec 11 2000 $C/inputs/vector.csv 200              # reverse kNN
db exec 12 $C/inputs/set.csv 10                       # outlier among 5 vectors
db clean
```

Results go to standard output, so they can be saved with `> out.txt`. The parameters for the other datasets are in their
test plans (see [Testing the other datasets](#testing-the-other-datasets)). You can also use your own input file: one vector per line, numbers separated by commas,
saved inside the data folder. `db help` prints all commands.

### 9.2 Reproducing the measurements

`db test` does the whole cycle for a dataset: load, run the queries once, record the disk size, clean.

**Step 1. Test Set 1, no limits:**

```bash
podman compose -p lancedb07 down                  # start from a stopped database
db test cohere                                    # use --queries 1,2,4,8,11 if you want only the benchmark queries
```

**Step 2. Test Set 2, 1 core and 2 GiB RAM.** The database has to be restarted to get the new limits:

```bash
podman compose -p lancedb07 down
LIMITED=1 db test cohere
```

**Step 3. Check that the limits were applied** (while the container is still running):

```bash
podman compose -p lancedb07 exec db python -c "import os; print(os.sched_getaffinity(1), open('/sys/fs/cgroup/memory.max').read())"
```

It should print `{0} 2147483648`: only core 0, and 2 GiB in bytes.

**Step 4. Look at the results.** Each run prints a summary and writes `results/test_<dataset>_<profile>_<time>.csv`, where the
profile is `unrestricted` or `1cpu_2gb`. (The printed path `/results/...` is the path inside the container.) A run is correct
when every row has the status `ok` and query 1 says `passed`.

**Step 5. Stop the containers:**

```bash
podman compose -p lancedb07 down
```

`db test` runs every query in the test plan: all 12 with the data from Hugging Face, and only the five measured ones (1, 2, 4, 8, 11)
on the course server. Section 5 explains why and how to choose the queries yourself. Section 8.8 shows the output of a full run.

#### Testing the other datasets

The steps are the same as for `cohere`, only the dataset name changes:

| Short name | Name for the download | `train.csv` | Course server, no limits | Course server, 1 core and 2 GiB |
|---|---|---|---|---|
| `cohere` | `cohere-small-100k` | 0.96 GB | 7 min | 14 min |
| `nytimes` | `nytimes-256-angular` | 1.0 GB | 74 min | 103 min |
| `glove` | `glove-200-angular` | 3.0 GB | 2 h 38 min | 3 h 17 min |
| `ccnews` | `ccnews-nomic-768-normalized` | 5.2 GB | 26 min | 6 h 30 min |

The times are for one `db test` with the five measured queries. Most of it is query 1.

On your own computer, download the dataset first (not needed on the course server), then run both test sets:

```bash
DATASET=glove-200-angular podman compose -p lancedb07 --profile download run --rm download
podman compose -p lancedb07 down
db test glove
podman compose -p lancedb07 down
LIMITED=1 db test glove
```

All four at once: use `DATASET=all` for the download (about 20 GB of free disk space is needed) and `db test all` for the test.

To run single queries on another dataset, load it and take the parameters from its test plan. Each line is a query number and its
parameters, and the file paths are relative to the dataset folder:

```bash
db load glove
cat $D/glove-200-angular/test_plan.txt
db exec 2 $D/glove-200-angular/inputs/vector.csv 10
db exec 5 $D/glove-200-angular/inputs/vector.csv 0.650985
```

`$D` is the data folder set at the start of this section.

**What to expect.** On a laptop (Apple M3), query 1 on `cohere` took about 2 minutes without limits and 3 minutes with them.
All datasets on the course server took 4 h 25 min without limits and 11 h 44 min with them. Your times will differ from
section 8, but the disk sizes, the number of returned vectors and the result of query 1 should be the same (recall may differ
in the last digit because of ties). On macOS, "no limits" means the limits of the Podman virtual machine.

For long runs on the course server, start the test in the background so that it survives logging out (this needs
`loginctl enable-linger "$USER"` once):

```bash
mkdir -p logs
nohup db test all > logs/run.log 2>&1 < /dev/null & disown
```

### 9.3 Cleaning up

```bash
scripts/clean.sh        # stops the containers and deletes lancedb_data/; keeps data/ and results/
```

The downloaded datasets are in `data/` and can be deleted by hand.

### 9.4 Running without containers (for development)

This needs Python 3.12 or newer and [`uv`](https://docs.astral.sh/uv/). Download the data first (section 4.1, step 4, or
`uv run python scripts/download.py --dataset cohere`).

```bash
uv sync --extra db
uv run --extra db python scripts/test_goals.py                 # tests all queries on small synthetic data, no download needed
uv run --extra db uvicorn lancedb_bench.server:app --port 8000   # terminal 1: the database server
uv run db load cohere                                          # terminal 2: the client
uv run db exec 2 queries/cohere-small-100k/inputs/vector.csv 10
```

## 10. Self-evaluation

**What works**

- All 12 queries run on all four datasets on the course server, using exact search without an index.
- Query 1 passed in both test sets (recall at least 0.999865, distance error at most 8.9e-7).
- An end-to-end test (`scripts/test_goals.py`) compares the queries with NumPy.
- `db test` records latency, CPU time and disk size, and the 1 core / 2 GiB limits work under rootless Podman.

**Shortcomings and how we would fix them**

| Shortcoming | Effect | Possible fix |
|---|---|---|
| Every search scans the whole table, without AVX2 | 0.32–1.23 s per scan; query 1 on `glove` (10 000 scans) takes 2 h 34 min, or 3 h 12 min limited | Use an approximate index (IVF_PQ or HNSW) where recall >= 0.95 is enough, and a CPU with AVX2 with the standard package - it was not possible due to unified setup for all teams but would be beneficial in real-life scenario |
| `ccnews` does not fit in the cache with 2 GiB RAM | queries are 14–24 times slower | Store vectors as `float16` (about half the size, around 726 MB), or give the container more memory |
| Extra cores are not used efficiently (seen on `glove`) | one core needed 43–46% less CPU time than 16 vCPUs | Try limiting the number of LanceDB threads |
| Loading builds large temporary strings | batches of 50 000 rows reach 2 GiB on `ccnews` | Parse the CSV vectors directly into Arrow; for now we use smaller batches |
| Query 11 checks only the m nearest vectors | results outside these candidates are missed | Use a larger m; every extra candidate costs one more scan |
| Each step is measured once, with a warm cache | we do not know the spread or the cold-cache times | Repeat each query several times and also test after clearing the cache |

