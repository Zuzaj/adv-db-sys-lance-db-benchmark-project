# Shared query inputs and commands

One test plan per dataset, `<dataset>/test_plan.txt`, with one query per line written as the parameters of `db exec`
(`db test cohere --plan queries/cohere-small-100k/test_plan.txt`). The official shared inputs and plans are on the benchmark server
(`~/ADB/<dataset>/inputs/{vector,pair,set}.csv`, `~/ADB/<dataset>/test_plan.txt`): use those for results that are compared across teams.
These local plans and inputs are also published with the datasets on Hugging Face (`zuzaj/ADB`), and `scripts/download.py` fetches them.
Regenerate everything with `uv run python scripts/make_query_inputs.py` (needs `data/<dataset>/test.csv` and `train.csv`; takes a few minutes).

**Input files** (one vector per line, comma-separated, no brackets). Query 1 uses `test.csv` and `ground_truth.csv`; the inputs of the
other queries are synthetic vectors that are not in `test.csv` or `train.csv`: a test row plus seeded random noise, renormalized
(cosine distance about 0.04 from its source row), so queries return a reasonable number of vectors on every dataset:

| File | Content |
|---|---|
| `inputs/vector.csv` | 1 synthetic vector |
| `inputs/set.csv` | 5 synthetic vectors: the first 5 of 300 that have 10 to 100 neighbors inside the radius of queries 5, 6 and 8 (no empty sphere) |
| `inputs/pair.csv` | 2 synthetic vectors |

The folder `queries/<dataset>/` has the same layout as `~/ADB/<dataset>/` (`test_plan.txt` and `inputs/`), so its contents can be copied there as they are: paths in the plan are relative to the plan's folder.

**Conventions.** Distance is cosine distance `1 - cos(a, b)`, so every distance parameter is in [0, 2] and all comparisons
are inclusive. IDs are 0-based row positions in `train.csv`. Only `train.csv` is loaded into the database.
Radii are midpoints between two neighbor distances (computed exactly from `train.csv`), so expected counts are unambiguous
(the generator prints them).

| # | Command | Parameters | Computes |
|---|---|---|---|
| 1 | `db exec 1 <test.csv> <ground_truth.csv>` | the two CSV files | Check all test queries against the ground truth |
| 2 | `db exec 2 <vector file> <k>` | 1 vector, k | k nearest neighbors |
| 3 | `db exec 3 <vectors file> <k>` | n vectors, k | k nearest neighbors of each vector |
| 4 | `db exec 4 <vectors file> <k>` | n vectors, k in total | k vectors closest to any vector of the set (distance to the set = minimum over its members) |
| 5 | `db exec 5 <vector file> <distance>` | 1 vector, distance | All vectors within the distance |
| 6 | `db exec 6 <vectors file> <distance>` | n vectors, distance | Per vector: count, then the vectors within the distance |
| 7 | `db exec 7 <vector file> <r_min> <r_max>` | 1 vector, two radii | All vectors with r_min <= distance <= r_max |
| 8 | `db exec 8 <vectors file> <distance>` | n vectors, distance | Mean, median, stdev, variance of the vectors within the distance |
| 9 | `db exec 9 <vectors file>` | 2 vectors | Nearest neighbor of their midpoint |
| 10 | `db exec 10 <id_from> <id_to>` | two ids | Vectors with id_from <= id <= id_to |
| 11 | `db exec 11 <k> <vector file> <m>` | k, 1 vector, m | Reverse kNN: of the m nearest vectors of V, those that have V among their k nearest neighbors |
| 12 | `db exec 12 <vectors file> <k>` | n vectors, k | The vector with the largest distance to its k-th neighbor |

Agreed: query 4 uses the nearest-member definition and the database is searched as is (input vectors that are stored are
returned at distance 0, nothing is excluded). Query 11 follows group 02's definition: candidates are the m nearest vectors of V
(a larger m finds more), and x is a result when fewer than k other vectors are strictly closer to x than V (a tie with the
k-th neighbor counts as in). For the synthetic `vector.csv`, query 11 with k=100, m=200 returns 42, 16 and 10 vectors on nytimes, glove and ccnews but none on cohere, so the cohere plan uses k=2000 (6 vectors; exact counts computed from `train.csv`). Query 8 prints one line per input vector, `mean,median,stdev,variance` (population stdev and
variance; `,,,` for an empty sphere). Query 12 counts the vector itself as the 1st neighbor if it is stored.
Query 1 reports recall@k against `ground_truth.csv`; we run without an index (exact flat scan), so recall is about 1.0 (the rest are distance ties) and it passes at recall >= 0.95.
Output of queries 2-12: the stored vectors, one per line, comma-separated float32 numbers (query 6: first a line of counts,
query 8: statistics lines, query 12: the input vector).
The CLI of this repository takes exactly these commands. Use the exact inputs and plan of the shared dataset
folders on the benchmark server (`~/ADB/<dataset>/inputs/`, `test_plan.txt`) when comparing across groups.