"""Goals 2-12 of the class baseline (section 8), run inside the db container next to the embedded LanceDB.

Every goal returns {"lines": [...], "note": "..."}: `lines` are the result (printed to stdout by the CLI, one vector
per line as comma-separated numbers, nearest first, unless the goal says otherwise), `note` is extra information for stderr.
Bad parameters raise InvalidParameters (CLI exit code 2); a missing precondition raises NotReady (exit code 1).
Goal 1 (ground truth check) is orchestrated by the client over POST /search.
"""
import statistics
from dataclasses import dataclass

import numpy as np

from lancedb_bench.config import Dataset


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

    @classmethod
    def open(cls, db, ds: Dataset) -> "Context":
        table = db.open_table(ds.table)
        return cls(ds, table, table.count_rows(), table.schema.field("vector").type.list_size)


def search(ctx: Context, vec: np.ndarray, k: int):
    """One exact KNN search returning an Arrow table of (id, _distance). There is no vector index, so LanceDB scans the
    whole table; `bypass_vector_index()` makes that explicit. `_distance` is selected explicitly because LanceDB adds it
    anyway (and warns on every call if it is not selected)."""
    q = ctx.table.search(vec).distance_type(ctx.ds.metric).bypass_vector_index().limit(k).select(["id", "_distance"])
    return q.to_arrow()


def range_search_all(
    ctx: Context, vec: np.ndarray, upper: float, lower: float | None = None
) -> list[tuple[int, float]]:
    """All vectors with cosine distance in [lower, upper] (exact, sorted by distance).

    Flat scan: `bypass_vector_index()` + `distance_range` (exact; there is no index). With an IVF_PQ index `distance_range`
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
