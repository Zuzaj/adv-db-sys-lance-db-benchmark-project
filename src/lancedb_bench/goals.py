"""Goals 2-12 of the class baseline (section 8), run inside the db container next to the embedded LanceDB.

Every goal returns {"lines": [...], "note": "..."}: `lines` are the result (printed to stdout by the CLI, one vector
per line as comma-separated numbers, nearest first, unless the goal says otherwise), `note` is extra information for stderr.
Bad parameters raise InvalidParameters (CLI exit code 2); a missing precondition raises NotReady (exit code 1).
Goal 1 (ground truth check) is orchestrated by the client over POST /search; the old per-setting benchmark
(`Client.run_benchmark`, scripts/bench.py) records client end-to-end and DB-internal latency.
"""
import json
import statistics
import time
from dataclasses import dataclass

import numpy as np

from lancedb_bench.config import DEFAULT_NPROBES, PASSES, REFINE_FACTOR, WARMUP, Dataset
from lancedb_bench.metrics import recall_at_k

MAX_RESULTS = 100  # a goal returns at most 100 results
RECALL_TARGET = 0.95  # recall@10 every index has to reach at some setting (baseline section 3)


class InvalidParameters(ValueError):
    """The caller gave parameters outside the allowed ranges."""


class NotReady(RuntimeError):
    """A precondition is missing."""


@dataclass
class Context:
    ds: Dataset
    table: object
    rows: int
    dim: int
    max_k: int  # not more than the true neighbors per query of the dataset, and not more than 100
    test_queries: int | None  # None: unknown (no manifest)

    @classmethod
    def open(cls, db, ds: Dataset) -> "Context":
        table = db.open_table(ds.table)
        manifest = json.loads(ds.manifest_path.read_text()) if ds.manifest_path.exists() else {}
        return cls(
            ds,
            table,
            table.count_rows(),
            table.schema.field("vector").type.list_size,
            min(MAX_RESULTS, manifest.get("neighbors_per_query", MAX_RESULTS)),
            manifest.get("queries"),
        )

    def check_id(self, row_id: int, name: str = "id") -> None:
        if not 0 <= row_id < self.rows:
            raise InvalidParameters(f"{name} must be from 0 to {self.rows - 1} for {self.ds.name}, got {row_id}")

    def check_ids(self, ids: list[int]) -> None:
        if not ids:
            raise InvalidParameters("ids list must not be empty")
        for row_id in ids:
            self.check_id(row_id)

    def check_k(self, k: int) -> None:
        if not 1 <= k <= self.max_k:
            raise InvalidParameters(f"k must be from 1 to {self.max_k} for {self.ds.name}, got {k}")


def check_radius(radius: float, name: str = "radius") -> None:
    if not 0 <= radius <= 2:
        raise InvalidParameters(f"{name} is a cosine distance from 0 to 2, got {radius}")


def fetch_vector(ctx: Context, row_id: int) -> np.ndarray:
    ctx.check_id(row_id)
    rows = ctx.table.search().where(f"id = {row_id}").select(["vector"]).limit(1).to_arrow()
    return np.array(rows["vector"][0].as_py(), dtype=np.float32)


def fetch_vectors(ctx: Context, ids: list[int]) -> dict[int, np.ndarray]:
    """Fetch multiple stored vectors by id in one lookup."""
    ctx.check_ids(ids)
    unique_ids = list(dict.fromkeys(ids))
    id_list = ", ".join(str(i) for i in unique_ids)
    rows = ctx.table.search().where(f"id IN ({id_list})").select(["id", "vector"]).limit(len(unique_ids)).to_arrow()
    return {
        int(i): np.array(v, dtype=np.float32)
        for i, v in zip(rows["id"].to_pylist(), rows["vector"].to_pylist())
    }


def search(
    ctx: Context,
    vec: np.ndarray,
    k: int,
    nprobes: int = DEFAULT_NPROBES,
    where: str | None = None,
    exact: bool = False,
):
    """One KNN search returning an Arrow table of (id, _distance). `_distance` is selected explicitly because LanceDB
    adds it anyway (and warns on every call if it is not selected)."""
    q = ctx.table.search(vec).distance_type(ctx.ds.metric).limit(k).select(["id", "_distance"])
    if where:
        q = q.where(where, prefilter=True)
    q = q.bypass_vector_index() if exact else q.nprobes(nprobes).refine_factor(REFINE_FACTOR)
    return q.to_arrow()


def range_search_all(
    ctx: Context, vec: np.ndarray, upper: float, lower: float | None = None
) -> list[tuple[int, float]]:
    """All vectors with cosine distance in [lower, upper] (exact, sorted by distance).

    Flat scan: `bypass_vector_index()` + `distance_range`. The IVF_PQ index is approximate (unprobed partitions, PQ
    distances), which would make a count or a statistic depend on nprobes. Used with the index, `distance_range` also
    returned far too few rows in LanceDB 0.40.0 (1 instead of 43 on glove-200). `distance_range` is half-open
    [lower, upper), so the upper bound is nudged and the result is post-filtered to be inclusive."""
    kwargs = {"upper_bound": upper + 1e-6}
    if lower is not None:
        kwargs["lower_bound"] = lower
    res = (
        ctx.table.search(vec).distance_type(ctx.ds.metric).bypass_vector_index()
        .distance_range(**kwargs).limit(ctx.rows).select(["id", "_distance"]).to_arrow()
    )
    return [
        (int(i), float(d))
        for i, d in zip(res["id"].to_pylist(), res["_distance"].to_pylist())
        if d <= upper and (lower is None or d >= lower)
    ]


def neighbors_of(ctx: Context, row_id: int, k: int, where: str | None = None) -> tuple[list[int], list[float]]:
    """k nearest neighbors of a stored vector without the vector itself (ask for k + 1)."""
    res = search(ctx, fetch_vector(ctx, row_id), k + 1, where=where)
    pairs = [(int(i), float(d)) for i, d in zip(res["id"].to_pylist(), res["_distance"].to_pylist()) if i != row_id]
    return [p[0] for p in pairs[:k]], [p[1] for p in pairs[:k]]


def as_lines(ids: list[int], dists: list[float]) -> list[str]:
    return [f"{i} {d:.6f}" for i, d in zip(ids, dists)]


# Goal 1 (`db 1 <test.csv> <ground_truth.csv>`) is client-driven in client.py (`Client.ground_truth_check`) via /search.
#
# Goals 2-12 follow the agreed common query list. Input vectors arrive as lists of numbers (the client read the files),
# the database is searched as is (an input vector that is stored in the table is its own nearest neighbor), ties are
# ordered by (distance, id), and every result vector is printed as comma-separated float32 numbers, one per line.


def check_k_rows(ctx: Context, k: int) -> None:
    if not 1 <= k <= ctx.rows:
        raise InvalidParameters(f"k must be from 1 to {ctx.rows} (rows of {ctx.ds.name}), got {k}")


def check_dim(ctx: Context, vectors: np.ndarray) -> np.ndarray:
    if vectors.shape[1] != ctx.dim:
        raise InvalidParameters(f"vectors have dimension {vectors.shape[1]}, {ctx.ds.name} has {ctx.dim}")
    return vectors.astype(np.float32)


def fmt_vector(vec) -> str:
    return ",".join(str(x) for x in np.asarray(vec, dtype=np.float32))


def fetch_by_ids(ctx: Context, ids: list[int]) -> dict[int, np.ndarray]:
    """Stored vectors of the given ids (chunked, so a large sphere does not build a huge filter)."""
    out: dict[int, np.ndarray] = {}
    unique = list(dict.fromkeys(ids))
    for start in range(0, len(unique), 2000):
        chunk = unique[start:start + 2000]
        rows = ctx.table.search().where(f"id IN ({', '.join(map(str, chunk))})").select(["id", "vector"]).limit(len(chunk)).to_arrow()
        out.update({int(i): np.asarray(v, dtype=np.float32) for i, v in zip(rows["id"].to_pylist(), rows["vector"].to_pylist())})
    return out


def vector_lines(ctx: Context, hits: list[tuple[int, float]]) -> list[str]:
    """Output lines (the stored vectors) for hits, in the hits' order."""
    vecs = fetch_by_ids(ctx, [i for i, _ in hits])
    return [fmt_vector(vecs[i]) for i, _ in hits]


def knn(ctx: Context, vec: np.ndarray, k: int) -> list[tuple[int, float]]:
    """k nearest (id, distance), ordered by (distance, id)."""
    res = search(ctx, vec, k)
    hits = [(int(i), float(d)) for i, d in zip(res["id"].to_pylist(), res["_distance"].to_pylist())]
    return sorted(hits, key=lambda h: (h[1], h[0]))


def sphere(ctx: Context, vec: np.ndarray, r: float, r_min: float | None = None) -> list[tuple[int, float]]:
    """Every (id, distance) with r_min <= distance <= r (exact flat scan), ordered by (distance, id)."""
    return sorted(range_search_all(ctx, vec, r, r_min), key=lambda h: (h[1], h[0]))


def goal_2(ctx: Context, vectors: np.ndarray, k: int) -> dict:
    """db 2 <vector_file> <k>: the k nearest vectors of one vector."""
    check_k_rows(ctx, k)
    vec = check_dim(ctx, vectors)[0]
    return {"lines": vector_lines(ctx, knn(ctx, vec, k))}


def goal_3(ctx: Context, vectors: np.ndarray, ks: list[int]) -> dict:
    """db 3 <vectors_file> <k_list>: the k_i nearest vectors of each input vector, in input order (one k applies to all)."""
    vecs = check_dim(ctx, vectors)
    if len(ks) == 1:
        ks = ks * len(vecs)
    if len(ks) != len(vecs):
        raise InvalidParameters(f"{len(vecs)} vectors but {len(ks)} values of k")
    hits = []
    for vec, k in zip(vecs, ks):
        check_k_rows(ctx, k)
        hits.extend(knn(ctx, vec, k))
    return {"lines": vector_lines(ctx, hits)}


def goal_4(ctx: Context, vectors: np.ndarray, k: int) -> dict:
    """db 4 <vectors_file> <k>: the k vectors nearest to the set as a whole (distance = to the nearest member)."""
    check_k_rows(ctx, k)
    best: dict[int, float] = {}
    for vec in check_dim(ctx, vectors):
        for i, d in knn(ctx, vec, k):
            if i not in best or d < best[i]:
                best[i] = d
    top = sorted(best.items(), key=lambda h: (h[1], h[0]))[:k]
    return {"lines": vector_lines(ctx, top)}


def goal_5(ctx: Context, vectors: np.ndarray, distance: float) -> dict:
    """db 5 <vector_file> <distance>: all vectors within cosine distance <= distance (inclusive)."""
    return {"lines": vector_lines(ctx, sphere(ctx, check_dim(ctx, vectors)[0], distance))}


def goal_6(ctx: Context, vectors: np.ndarray, distance: float) -> dict:
    """db 6 <vectors_file> <distance>: line 1 = counts per input vector, then the sphere of each vector."""
    groups = [sphere(ctx, vec, distance) for vec in check_dim(ctx, vectors)]
    return {"lines": [",".join(str(len(g)) for g in groups)] + vector_lines(ctx, [h for g in groups for h in g])}


def goal_7(ctx: Context, vectors: np.ndarray, r_min: float, r_max: float) -> dict:
    """db 7 <vector_file> <r_min> <r_max>: all vectors with r_min <= distance <= r_max (donut)."""
    if r_min > r_max:
        raise InvalidParameters(f"r_min ({r_min}) must not be larger than r_max ({r_max})")
    return {"lines": vector_lines(ctx, sphere(ctx, check_dim(ctx, vectors)[0], r_max, r_min))}


def goal_8(ctx: Context, vectors: np.ndarray, distance: float) -> dict:
    """db 8 <vectors_file> <distance>: per input vector `mean,median,stdev,variance` of the distances within the sphere
    (population stdev/variance; an empty sphere gives `,,,`)."""
    lines = []
    for vec in check_dim(ctx, vectors):
        d = [dist for _, dist in sphere(ctx, vec, distance)]
        lines.append(",".join(repr(float(x)) for x in (
            statistics.fmean(d), statistics.median(d), statistics.pstdev(d), statistics.pvariance(d))) if d else ",,,")
    return {"lines": lines}


def goal_9(ctx: Context, vectors: np.ndarray) -> dict:
    """db 9 <vectors_file>: the nearest vector to the midpoint A/|A| + B/|B| of two input vectors."""
    if len(vectors) != 2:
        raise InvalidParameters(f"expected exactly 2 vectors, found {len(vectors)}")
    check_dim(ctx, vectors)
    a, b = vectors[0], vectors[1]
    mid = a / np.linalg.norm(a) + b / np.linalg.norm(b)
    if np.linalg.norm(mid) < 1e-9:
        raise InvalidParameters("A and B have opposite directions, the midpoint is undefined")
    return {"lines": vector_lines(ctx, knn(ctx, mid.astype(np.float32), 1))}


def goal_10(ctx: Context, begin: int, end: int) -> dict:
    """db 10 <begin> <end>: the stored vectors with begin <= id <= end, by ascending id."""
    if begin > end:
        raise InvalidParameters(f"begin ({begin}) must not be larger than end ({end})")
    rows = ctx.table.search().where(f"id >= {begin} AND id <= {end}").select(["id", "vector"]).limit(end - begin + 1).to_arrow()
    pairs = sorted(zip(rows["id"].to_pylist(), rows["vector"].to_pylist()))
    return {"lines": [fmt_vector(v) for _, v in pairs]}


def goal_11(ctx: Context, k: int, vectors: np.ndarray, m: int) -> dict:
    """db 11 <k> <vector_file> <m>: reverse kNN. Candidates X = the m nearest vectors of V; x in X is a result when fewer
    than k other vectors are strictly closer to x than V is (a tie with the k-th neighbor counts as in)."""
    check_k_rows(ctx, k)
    check_k_rows(ctx, m)
    vec = check_dim(ctx, vectors)[0]
    candidates = knn(ctx, vec, m)
    stored = fetch_by_ids(ctx, [i for i, _ in candidates])
    hits = []
    for x_id, d_xv in candidates:
        others = [d for i, d in knn(ctx, stored[x_id], k + 1) if i != x_id][:k]
        if len(others) < k or others[k - 1] >= d_xv:
            hits.append((x_id, d_xv))
    return {"lines": vector_lines(ctx, hits)}


def goal_12(ctx: Context, vectors: np.ndarray, k: int) -> dict:
    """db 12 <vectors_file> <k>: the input vector with the largest distance to its k-th nearest neighbor (ties: first)."""
    check_k_rows(ctx, k)
    best, best_dist = 0, -1.0
    for n, vec in enumerate(check_dim(ctx, vectors)):
        hits = knn(ctx, vec, k)
        if len(hits) < k:
            raise NotReady(f"the search returned {len(hits)} < k={k} vectors")
        if hits[k - 1][1] > best_dist:
            best, best_dist = n, hits[k - 1][1]
    return {"lines": [fmt_vector(vectors[best])]}


def run_setting(
    ctx: Context,
    queries: np.ndarray,
    truth: np.ndarray,
    k: int,
    nprobes: int,
    warmup: int = WARMUP,
    passes: int = PASSES,
) -> tuple[float, list[float]]:
    """In-process search helper (used by populate.py's quick recall check).
    Returns (recall@k from the first pass, all latencies in ms)."""
    for vec in queries[:warmup]:
        search(ctx, vec, k, nprobes)
    latencies, predicted = [], []
    for p in range(passes):
        for vec in queries:
            t0 = time.perf_counter_ns()
            res = search(ctx, vec, k, nprobes)
            latencies.append((time.perf_counter_ns() - t0) / 1e6)
            if p == 0:
                predicted.append(res["id"].to_pylist())
    return recall_at_k(predicted, truth, k), latencies


GOAL_FUNCTIONS = {
    2: goal_2,
    3: goal_3,
    4: goal_4,
    5: goal_5,
    6: goal_6,
    7: goal_7,
    8: goal_8,
    9: goal_9,
    10: goal_10,
    11: goal_11,
    12: goal_12,
}
