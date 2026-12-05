"""Legacy goals from the earlier baseline draft (old goals 3-6: modulo-prefilter KNN and K-means clustering).

Retains the original `goal_3`..`goal_6` names from the earlier draft (old goals 1, 2, 7, 8 became active goals
2, 5, 17, 1). Kept outside the main benchmark flow and CLI after clustering was dropped in class (section 4).
Not registered in `spec.GOALS` or `server.py`.
"""
import time

import numpy as np
import pyarrow as pa
from lancedb.index import Bitmap

from lancedb_bench import results
from lancedb_bench.goals import Context, InvalidParameters, NotReady, as_lines, neighbors_of
from lancedb_bench.metrics import PeakRss

CLUSTER_COLUMN = "cluster_id"


def goal_3(ctx: Context, row_id: int, k: int, percent: int) -> dict:
    """Old goal 3: the k nearest neighbors among vectors with id mod 100 < percent."""
    ctx.check_k(k)
    if not 1 <= percent <= 100:
        raise InvalidParameters(f"percent must be from 1 to 100, got {percent}")
    return {"lines": as_lines(*neighbors_of(ctx, row_id, k, where=f"id % 100 < {percent}"))}


def load_unit_vectors(ctx: Context) -> np.ndarray:
    """All vectors ordered by id (= row position) and scaled to unit length, as float32 (n x dim)."""
    arrow = ctx.table.to_arrow()
    ids = arrow["id"].to_numpy()
    vectors = arrow["vector"].combine_chunks().values.to_numpy(zero_copy_only=False).reshape(ctx.rows, ctx.dim)
    vectors = vectors[np.argsort(ids)].astype(np.float32, copy=True)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors /= np.where(norms == 0, 1, norms)
    return vectors


def kmeans(vectors: np.ndarray, clusters: int, iterations: int, chunk: int = 20_000) -> np.ndarray:
    """Spherical K-means: the vectors with ids 0..clusters-1 are the starting centers, cosine distance,
    exactly `iterations` iterations, no early stop, no random numbers. An empty cluster keeps its center."""
    n = len(vectors)
    centers = vectors[:clusters].copy()
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(iterations):
        unit = centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
        sums = np.zeros_like(centers)
        counts = np.zeros(clusters, dtype=np.float32)
        for s in range(0, n, chunk):
            block = vectors[s:s + chunk]
            labels[s:s + chunk] = (block @ unit.T).argmax(axis=1)
            onehot = np.zeros((len(block), clusters), dtype=np.float32)
            onehot[np.arange(len(block)), labels[s:s + chunk]] = 1
            sums += onehot.T @ block
            counts += onehot.sum(axis=0)
        filled = counts > 0
        centers[filled] = sums[filled] / counts[filled, None]
    return labels


def goal_4(ctx: Context, clusters: int, iterations: int) -> dict:
    """Old goal 4: K-means outside the engine (numpy, in the db container); stores cluster_id + bitmap index."""
    if not 1 <= clusters <= ctx.rows:
        raise InvalidParameters(f"clusters must be from 1 to {ctx.rows}, got {clusters}")
    if iterations < 1:
        raise InvalidParameters(f"iterations must be at least 1, got {iterations}")
    t0 = time.perf_counter()
    with PeakRss() as peak:
        labels = kmeans(load_unit_vectors(ctx), clusters, iterations)
        if CLUSTER_COLUMN not in ctx.table.schema.names:
            ctx.table.add_columns(pa.field(CLUSTER_COLUMN, pa.int32()))
        ctx.table.merge_insert("id").when_matched_update_all().execute(
            pa.table({"id": np.arange(ctx.rows, dtype=np.int64), CLUSTER_COLUMN: labels}))
        ctx.table.create_index(CLUSTER_COLUMN, config=Bitmap(), replace=True)
        ctx.table.optimize()
    seconds = time.perf_counter() - t0
    results.set_last_value("build.csv", ctx.ds.name, "kmeans_s", round(seconds, 2))
    sizes = np.bincount(labels, minlength=clusters)
    return {"lines": [f"{c} {s}" for c, s in enumerate(sizes)],
            "note": f"K-means took {seconds:.1f} s, peak memory {peak.peak_mb:.0f} MB (legacy, numpy in db container)"}


def cluster_of(ctx: Context, row_id: int) -> int:
    ctx.check_id(row_id)
    if CLUSTER_COLUMN not in ctx.table.schema.names:
        raise NotReady("no clustering stored yet: run legacy_goals.goal_4 first")
    rows = ctx.table.search().where(f"id = {row_id}").select([CLUSTER_COLUMN]).limit(1).to_arrow()
    cluster = rows[CLUSTER_COLUMN][0].as_py()
    if cluster is None:
        raise NotReady("no clustering stored yet: run legacy_goals.goal_4 first")
    return cluster


def goal_5(ctx: Context, row_id: int) -> dict:
    """Old goal 5: the cluster of a stored vector."""
    return {"lines": [str(cluster_of(ctx, row_id))]}


def goal_6(ctx: Context, row_id: int, k: int) -> dict:
    """Old goal 6: the k nearest neighbors inside the cluster of the vector."""
    ctx.check_k(k)
    cluster = cluster_of(ctx, row_id)
    return {"lines": as_lines(*neighbors_of(ctx, row_id, k, where=f"{CLUSTER_COLUMN} = {cluster}"))}


LEGACY_GOAL_FUNCTIONS = {3: goal_3, 4: goal_4, 5: goal_5, 6: goal_6}
