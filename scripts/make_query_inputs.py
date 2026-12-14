"""Create the query input files and the commands for the four class datasets.

Query 1 uses test.csv and ground_truth.csv of the dataset. The inputs of queries 2-12 are NOT rows of test.csv or train.csv:
they are synthetic vectors, each a test row with seeded random noise added and renormalized (cosine distance about 0.04 from its
source), so they look like real data but are not stored in the database:
  - vector.csv  1 vector
  - set.csv     5 vectors  (the first 5 of 300 generated ones that have 10 to 100 neighbors inside the radius of query 5,
                            so queries 6 and 8 never get an empty sphere)
  - pair.csv    2 vectors
(the shared inputs on the benchmark server are ~/ADB/<dataset>/inputs/{vector,set,pair}.csv: those are the official ones, use them,
with ~/ADB/<dataset>/test_plan.txt, for comparable results. These generated ones are for local runs.)
There is no ground truth for synthetic vectors, so the exact distances to every train vector are computed here with NumPy
(streaming train.csv). Each radius is the midpoint between two consecutive neighbor distances, so the expected counts are
unambiguous.

Usage: uv run python scripts/make_query_inputs.py
Output: queries/<dataset>/inputs/{vector,set,pair}.csv and queries/<dataset>/test_plan.txt: the same layout as ~/ADB/<dataset>/, so both can be copied there (for `db test <dataset> --plan queries/<dataset>/test_plan.txt`)
"""
import sys
from pathlib import Path

import numpy as np

from lancedb_bench.data import read_queries, stream_vectors

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "queries"
DATASETS = ["glove-200-angular", "ccnews-nomic-768-normalized", "nytimes-256-angular", "cohere-small-100k"]
MIN_GAP = 1e-5  # distance gap needed around a radius so rounding to 6 decimals cannot change a count

ONE, TWO = [0], [6, 7]
SET_POOL, SET_MIN, SET_MAX = 300, 10, 100  # set members: the first 5 of SET_POOL generated vectors with SET_MIN..SET_MAX neighbors inside the radius
NOISE, SEED, K_KEEP = 0.3, 42, 300  # noise relative to the unit test vector (cosine distance ~0.04); neighbor distances kept per query
K_KNN, K_TOTAL, K_OUTLIER, K_REVERSE, M_REVERSE = 10, 20, 10, 100, 200  # reverse kNN: k, and m candidates (group 02 test plan)
# Query 11 returns the m nearest vectors x of V that have V among their k nearest neighbors. For the synthetic vector.csv, k=100 gives
# (exact, computed from train.csv) 42 / 16 / 10 vectors for nytimes / glove / ccnews but 0 for cohere, which needs k=2000 (6 vectors).
K_REVERSE_BY_DATASET = {"cohere-small-100k": 2000}
RANKS = {"sphere": 50, "donut_min": 20, "donut_max": 60}  # neighbors inside the radius
ID_FROM, ID_TO = 100, 109


def unit(m: np.ndarray) -> np.ndarray:
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-30)  # a zero vector stays zero (distance 1)


def synthetic_vectors(test: np.ndarray) -> tuple[list[str], np.ndarray]:
    """One synthetic vector per test row: the unit test vector plus seeded Gaussian noise, renormalized. Returns the text
    lines (as written to the files) and the float32 values exactly as the database will read them."""
    rng = np.random.default_rng(SEED)
    v = unit(unit(test.astype(np.float64)) + NOISE * unit(rng.standard_normal(test.shape)))
    texts = [",".join(f"{x:.7g}" for x in row) for row in v]
    return texts, np.array([[float(x) for x in t.split(",")] for t in texts], dtype=np.float32)


def nearest_distances(train_path: Path, queries: np.ndarray) -> list[list[float]]:
    """Exact cosine distances (1 - cos) of the K_KEEP nearest train vectors of every query, ascending (train.csv streamed)."""
    q = unit(queries).astype(np.float32)
    best = np.full((len(q), K_KEEP), np.inf, dtype=np.float32)
    for _, vecs in stream_vectors(train_path, 50_000):
        d = 1.0 - unit(vecs) @ q.T  # (rows, queries)
        best = np.partition(np.concatenate([best, d.T], axis=1), K_KEEP - 1, axis=1)[:, :K_KEEP]
    return np.sort(best, axis=1).astype(np.float64).tolist()


def radius_after(dists: list[float], n: int) -> float:
    """Radius that contains about the n nearest neighbors: the midpoint of the first gap after rank n that is wide enough."""
    for i in range(n, len(dists) - 1):
        lo, hi = dists[i - 1], dists[i]
        if hi - lo >= 2 * MIN_GAP:
            return round((lo + hi) / 2, 6)
    raise ValueError(f"no usable gap after rank {n}")


def write_vectors(path: Path, ids: list[int], texts: list[str]) -> None:
    path.write_text("\n".join(texts[i] for i in ids) + "\n")


def build(name: str) -> dict:
    d = DATA / name
    _, test = read_queries(d / "test.csv", SET_POOL)
    texts, queries = synthetic_vectors(test)
    gt = dict(enumerate(nearest_distances(d / "train.csv", queries)))  # exact distances of every synthetic vector
    dim = queries.shape[1]
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    r_sphere = radius_after(gt[0], RANKS["sphere"])
    # set members: the radius must lie inside every member's neighbor list (counts follow from the exact distances), leave a safe
    # gap to every neighbor distance, and contain 10..100 neighbors, so queries 6 and 8 get a non-empty sphere for every member
    FIVE = [q for q in range(SET_POOL) if q not in ONE + TWO and r_sphere < gt[q][-1]
            and SET_MIN <= sum(x <= r_sphere for x in gt[q]) <= SET_MAX
            and min(abs(x - r_sphere) for x in gt[q]) > MIN_GAP][:5]
    assert len(FIVE) == 5, f"{name}: only {len(FIVE)} suitable set members among {SET_POOL} generated vectors"
    (out / "inputs").mkdir(exist_ok=True)
    write_vectors(out / "inputs" / "vector.csv", ONE, texts)
    write_vectors(out / "inputs" / "set.csv", FIVE, texts)
    write_vectors(out / "inputs" / "pair.csv", TWO, texts)

    r_min, r_max = radius_after(gt[0], RANKS["donut_min"]), radius_after(gt[0], RANKS["donut_max"])
    r_set = r_sphere  # the same radius as query 5
    # expected counts from the exact distances (valid because every radius is below the K_KEEP-th distance)
    assert max(r_sphere, r_max) < gt[0][-1] and all(r_set < gt[q][-1] for q in FIVE)
    counts_set = [sum(x <= r_set for x in gt[q]) for q in FIVE]
    margin = min(min(abs(x - r_set) for x in gt[q]) for q in FIVE)
    assert margin > 1e-6, f"{name}: a neighbor distance is within {margin} of the set radius {r_set}"
    expected = {
        "q5_sphere_count": sum(x <= r_sphere for x in gt[0]),
        "set_source_test_rows": FIVE,
        "q6_counts_per_vector": counts_set,
        "q6_min_gap_to_radius": margin,
        "q7_donut_count": sum(r_min <= x <= r_max for x in gt[0]),
    }
    # the test plan: one query per line, written as the parameters of `db exec` (paths relative to this folder or to data/<name>/)
    steps = [
        "1 test.csv ground_truth.csv",
        f"2 inputs/vector.csv {K_KNN}",
        f"3 inputs/set.csv {K_KNN}",
        f"4 inputs/set.csv {K_TOTAL}",
        f"5 inputs/vector.csv {r_sphere}",
        f"6 inputs/set.csv {r_set}",
        f"7 inputs/vector.csv {r_min} {r_max}",
        f"8 inputs/set.csv {r_set}",
        "9 inputs/pair.csv",
        f"10 {ID_FROM} {ID_TO}",
        f"11 {K_REVERSE_BY_DATASET.get(name, K_REVERSE)} inputs/vector.csv {M_REVERSE}",
        f"12 inputs/set.csv {K_OUTLIER}",
    ]
    header = "# test plan (paths relative to this file's folder, i.e. the dataset folder: copy this file and inputs/ to ~/ADB/<dataset>/); run: db test <dataset>"
    (out / "test_plan.txt").write_text("\n".join([header] + steps) + "\n")
    return {"name": name, "dim": dim, "expected": expected}


def main() -> int:
    OUT.mkdir(exist_ok=True)
    results = [build(n) for n in DATASETS]
    for r in results:
        print(r["name"], r["dim"], r["expected"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
