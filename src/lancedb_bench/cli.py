"""`db <goal> <params...>` command line. Goals 1 and 8 are defined so far; 2-7 are still TBD with the class."""
import sys
import time

import h5py
import lancedb
import numpy as np

from lancedb_bench.config import DB_URI, get_dataset, read_info
from lancedb_bench.metrics import calculate_recall_at_k, compute_latency_stats

# Query settings for the CLI (see README: reference index)
NPROBES = 100
REFINE_FACTOR = 20

USAGE = """Usage (dataset from $DATASET, default glove-200-cosine):
  db 1 <id> <k>           KNN of a stored vector (the vector itself is excluded)
  db 8 <n_queries> <k>    batch KNN over the first n test queries, with recall@k and latency"""


def search(table, metric: str, vec, k: int):
    return (
        table.search(vec).distance_type(metric).nprobes(NPROBES).refine_factor(REFINE_FACTOR)
        .limit(k).select(["id", "_distance"])
    )


def goal_1(table, metric: str, row_id: int, k: int) -> None:
    rows = table.search().where(f"id = {row_id}").select(["vector"]).limit(1).to_arrow()
    if rows.num_rows == 0:
        sys.exit(f"vector id {row_id} not found")
    vec = np.array(rows["vector"][0].as_py(), dtype=np.float32)
    res = search(table, metric, vec, k + 1).to_arrow()  # request k+1: the vector finds itself at distance 0
    hits = [(i, d) for i, d in zip(res["id"].to_pylist(), res["_distance"].to_pylist()) if i != row_id][:k]
    label = "squared_l2_distance" if metric == "l2" else f"{metric}_distance"  # LanceDB l2 is squared
    for rank, (i, d) in enumerate(hits, 1):
        print(f"{rank:>3}  id={i}  {label}={d:.6f}")


def goal_8(table, metric: str, n_queries: int, k: int) -> None:
    with h5py.File(get_dataset().path, "r") as f:
        queries = f["test"][:n_queries].astype(np.float32)
        truth = f["neighbors"][:n_queries]
    preds, times_ms = [], []
    for vec in queries:
        query = search(table, metric, vec, k)
        t0 = time.perf_counter_ns()
        res = query.to_arrow()
        times_ms.append((time.perf_counter_ns() - t0) / 1e6)
        preds.append(res["id"].to_pylist())
    print(f"queries={len(queries)} k={k} nprobes={NPROBES} refine_factor={REFINE_FACTOR}")
    print(f"recall@{k}: {calculate_recall_at_k(preds, truth, k)}")
    print(f"latency: {compute_latency_stats(times_ms)}")


def main() -> None:
    args = sys.argv[1:]
    if not args or not args[0].isdigit():
        sys.exit(USAGE)
    goal = int(args[0])
    if goal not in (1, 8):
        sys.exit(f"goal {goal} is not defined yet\n{USAGE}")
    try:
        if len(args) != 3:
            raise ValueError
        params = (int(args[1]), int(args[2]))
    except ValueError:
        sys.exit(USAGE)

    ds = get_dataset()
    metric = read_info(ds)["metric"]
    table = lancedb.connect(DB_URI).open_table(ds.table)
    t0 = time.perf_counter()
    (goal_1 if goal == 1 else goal_8)(table, metric, *params)
    print(f"[goal {goal} took {(time.perf_counter() - t0) * 1000:.1f} ms including Python-side work]")


if __name__ == "__main__":
    main()
