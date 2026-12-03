"""Goals of the class baseline (section 8), run inside the db container next to the embedded LanceDB.

Every goal returns {"lines": [...], "note": "..."}: `lines` are the result (printed to stdout by the CLI, nearest
first, as `id distance` unless stated otherwise), `note` is extra information for stderr.
Bad parameters raise InvalidParameters (CLI exit code 2); a missing precondition raises NotReady (exit code 1).
Goal 1 (benchmark) is orchestrated by the client across /benchmark/* and /search so both client end-to-end latency
and DB-internal search latency are recorded.
"""
import json
import time
from dataclasses import dataclass

import numpy as np

from lancedb_bench.config import DEFAULT_NPROBES, PASSES, REFINE_FACTOR, WARMUP, Dataset
from lancedb_bench.metrics import recall_at_k

MAX_RESULTS = 100  # a goal returns at most 100 results
RECALL_TARGET = 0.95  # recall@10 every index has to reach at some setting (baseline section 3)
RANGE_INITIAL_LIMIT = 1000  # adaptive initial limit for full-sphere goals (6, 11)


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


def _inclusive_upper(bound: float) -> float:
    """LanceDB distance_range is half-open [lower, upper); nudge upper slightly so exact boundary hits survive."""
    return max(float(np.nextafter(np.float32(bound), np.float32(np.inf))), bound + 1e-6)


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
    lower_bound: float | None = None,
    upper_bound: float | None = None,
):
    """One KNN search returning an Arrow table of (id, _distance). `_distance` is selected explicitly because LanceDB
    adds it anyway (and warns on every call if it is not selected)."""
    q = ctx.table.search(vec).distance_type(ctx.ds.metric).limit(k).select(["id", "_distance"])
    if where:
        q = q.where(where, prefilter=True)
    if lower_bound is not None or upper_bound is not None:
        q = q.distance_range(lower_bound=lower_bound, upper_bound=upper_bound)
    q = q.bypass_vector_index() if exact else q.nprobes(nprobes).refine_factor(REFINE_FACTOR)
    return q.to_arrow()


def range_search_all(ctx: Context, vec: np.ndarray, radius: float, nprobes: int = DEFAULT_NPROBES) -> list[tuple[int, float]]:
    """All vectors within cosine distance `radius` (inclusive) using adaptive limits so dense spheres are not truncated."""
    upper = _inclusive_upper(radius)
    limit = min(RANGE_INITIAL_LIMIT, ctx.rows)
    while True:
        res = search(ctx, vec, limit, nprobes=nprobes, upper_bound=upper)
        n = res.num_rows
        if n < limit or limit >= ctx.rows:
            break
        limit = min(limit * 2, ctx.rows)
    return [
        (int(i), float(d))
        for i, d in zip(res["id"].to_pylist(), res["_distance"].to_pylist())
        if d <= radius
    ]


def neighbors_of(ctx: Context, row_id: int, k: int, where: str | None = None) -> tuple[list[int], list[float]]:
    """k nearest neighbors of a stored vector without the vector itself (ask for k + 1)."""
    res = search(ctx, fetch_vector(ctx, row_id), k + 1, where=where)
    pairs = [(int(i), float(d)) for i, d in zip(res["id"].to_pylist(), res["_distance"].to_pylist()) if i != row_id]
    return [p[0] for p in pairs[:k]], [p[1] for p in pairs[:k]]


def as_lines(ids: list[int], dists: list[float]) -> list[str]:
    return [f"{i} {d:.6f}" for i, d in zip(ids, dists)]


# Goal 1 (`db 1 <n_queries> <k>`) is client-driven in client.py (`Client.run_benchmark`) via /benchmark/* and /search,
# so end-to-end client latency and DB-internal latency are both measured per query.


def goal_2(ctx: Context, row_id: int, k: int) -> dict:
    """db 2 <id> <k>: the k nearest neighbors of a stored vector (excluding itself)."""
    ctx.check_k(k)
    return {"lines": as_lines(*neighbors_of(ctx, row_id, k))}


def goal_3(ctx: Context, ids: list[int], k: int) -> dict:
    """db 3 <ids> <k>: the k nearest neighbors of each vector in <ids> (all members excluded)."""
    ctx.check_k(k)
    vecs = fetch_vectors(ctx, ids)
    exclude = set(ids)
    ask = min(k + len(exclude), ctx.rows)
    lines = []
    for member_id in ids:
        res = search(ctx, vecs[member_id], ask)
        pairs = [
            (int(i), float(d))
            for i, d in zip(res["id"].to_pylist(), res["_distance"].to_pylist())
            if i not in exclude
        ][:k]
        for nbr_id, dist in pairs:
            lines.append(f"{member_id} {nbr_id} {dist:.6f}")
    return {"lines": lines}


def goal_4(ctx: Context, ids: list[int], k: int) -> dict:
    """db 4 <ids> <k>: the k nearest neighbors of a set of stored vectors, k in total deduplicated (members excluded)."""
    ctx.check_k(k)
    vecs = fetch_vectors(ctx, ids)
    exclude = set(ids)
    ask = min(k + len(exclude), ctx.rows)
    best: dict[int, float] = {}
    for member_id in ids:
        res = search(ctx, vecs[member_id], ask)
        for i, d in zip(res["id"].to_pylist(), res["_distance"].to_pylist()):
            i = int(i)
            if i in exclude:
                continue
            d = float(d)
            if i not in best or d < best[i]:
                best[i] = d
    top = sorted(best.items(), key=lambda pair: (pair[1], pair[0]))[:k]
    return {"lines": as_lines([p[0] for p in top], [p[1] for p in top])}


def goal_5(ctx: Context, row_id: int, radius: float) -> dict:
    """db 5 <id> <radius>: all vectors within the cosine distance radius of a stored vector (at most 100)."""
    check_radius(radius)
    ids, dists = neighbors_of(ctx, row_id, MAX_RESULTS)
    inside = [(i, d) for i, d in zip(ids, dists) if d <= radius]
    note = f"{len(inside)} results within radius {radius}" + (" (limit of 100 reached)" if len(inside) == MAX_RESULTS else "")
    return {"lines": as_lines([p[0] for p in inside], [p[1] for p in inside]), "note": note}


def goal_6(ctx: Context, ids: list[int], radius: float) -> dict:
    """db 6 <ids> <radius>: count of distinct vectors within cosine distance radius of any vector in <ids> (members excluded)."""
    check_radius(radius)
    vecs = fetch_vectors(ctx, ids)
    exclude = set(ids)
    union_ids: set[int] = set()
    for member_id in ids:
        for nbr_id, _ in range_search_all(ctx, vecs[member_id], radius):
            if nbr_id not in exclude:
                union_ids.add(nbr_id)
    return {"lines": [str(len(union_ids))]}


def goal_7(ctx: Context, id_a: int, id_b: int, k: int) -> dict:
    """db 7 <id_a> <id_b> <k>: k nearest neighbors of the normalized midpoint of two stored vectors (both excluded)."""
    ctx.check_id(id_a, "id_a")
    ctx.check_id(id_b, "id_b")
    ctx.check_k(k)
    a = fetch_vector(ctx, id_a).astype(np.float64)
    b = fetch_vector(ctx, id_b).astype(np.float64)
    norm_a, norm_b = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        raise InvalidParameters("cannot compute normalized midpoint when a vector has zero norm")
    mid = a / norm_a + b / norm_b
    norm_mid = float(np.linalg.norm(mid))
    if norm_mid == 0.0:
        raise InvalidParameters("cannot compute normalized midpoint of opposite vectors (zero sum)")
    query = (mid / norm_mid).astype(np.float32)
    exclude = {id_a, id_b}
    res = search(ctx, query, min(k + len(exclude), ctx.rows))
    pairs = [
        (int(i), float(d))
        for i, d in zip(res["id"].to_pylist(), res["_distance"].to_pylist())
        if i not in exclude
    ][:k]
    return {"lines": as_lines([p[0] for p in pairs], [p[1] for p in pairs])}


def goal_10(ctx: Context, row_id: int, r_min: float, r_max: float) -> dict:
    """db 10 <id> <r_min> <r_max>: all vectors in the donut [r_min, r_max] around a stored vector (at most 100)."""
    check_radius(r_min, "r_min")
    check_radius(r_max, "r_max")
    if r_min > r_max:
        raise InvalidParameters(f"r_min ({r_min}) must not be larger than r_max ({r_max})")
    vec = fetch_vector(ctx, row_id)
    res = search(ctx, vec, MAX_RESULTS + 1, lower_bound=r_min, upper_bound=_inclusive_upper(r_max))
    inside = [
        (int(i), float(d))
        for i, d in zip(res["id"].to_pylist(), res["_distance"].to_pylist())
        if i != row_id and r_min <= d <= r_max
    ][:MAX_RESULTS]
    note = f"{len(inside)} results in [{r_min}, {r_max}]" + (" (limit of 100 reached)" if len(inside) == MAX_RESULTS else "")
    return {"lines": as_lines([p[0] for p in inside], [p[1] for p in inside]), "note": note}


def goal_11(ctx: Context, ids: list[int], radius: float) -> dict:
    """db 11 <ids> <radius>: batch analytics (count mean median stddev variance) of pooled distances within radius."""
    check_radius(radius)
    vecs = fetch_vectors(ctx, ids)
    pooled: list[float] = []
    for member_id in ids:
        for nbr_id, dist in range_search_all(ctx, vecs[member_id], radius):
            if nbr_id != member_id:
                pooled.append(dist)
    count = len(pooled)
    if count == 0:
        return {"lines": ["0 0.000000 0.000000 0.000000 0.000000"], "note": "no neighbors found within radius"}
    arr = np.asarray(pooled, dtype=np.float64)
    mean = float(np.mean(arr))
    median = float(np.median(arr))
    variance = float(np.var(arr, ddof=0))
    stddev = float(np.std(arr, ddof=0))
    return {"lines": [f"{count} {mean:.6f} {median:.6f} {stddev:.6f} {variance:.6f}"]}


def goal_13(ctx: Context, row_id: int) -> dict:
    """db 13 <id>: select: print the stored vector with this id as one line of numbers."""
    vec = fetch_vector(ctx, row_id)
    return {"lines": [" ".join(f"{float(v):.8g}" for v in vec)]}


def goal_14(ctx: Context, id_from: int, id_to: int) -> dict:
    """db 14 <id_from> <id_to>: count vectors with id_from <= id <= id_to (inclusive)."""
    ctx.check_id(id_from, "id_from")
    ctx.check_id(id_to, "id_to")
    if id_from > id_to:
        raise InvalidParameters(f"id_from ({id_from}) must not be larger than id_to ({id_to})")
    count = ctx.table.count_rows(filter=f"id >= {id_from} AND id <= {id_to}")
    return {"lines": [str(count)]}


def goal_17(ctx: Context, id_a: int, id_b: int) -> dict:
    """db 17 <id_a> <id_b>: the cosine distance between two stored vectors, computed in float64."""
    ctx.check_id(id_a, "id_a")
    ctx.check_id(id_b, "id_b")
    a, b = fetch_vector(ctx, id_a).astype(np.float64), fetch_vector(ctx, id_b).astype(np.float64)
    distance = 1 - float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    return {"lines": [f"{distance:.8f}"]}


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
    10: goal_10,
    11: goal_11,
    13: goal_13,
    14: goal_14,
    17: goal_17,
}
