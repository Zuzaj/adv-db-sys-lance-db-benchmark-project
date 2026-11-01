"""SIDE EXPERIMENT: compare in-process search with the HTTP wrapper (src/lancedb_bench/server.py).

Reports client-side total latency, server-side engine latency and their difference (wrapper overhead).
Needs the optional `server` extra and a running server (SERVER_URL, default http://localhost:8000).
"""
import json
import os
import time

import h5py
import httpx
import lancedb
import numpy as np

from lancedb_bench.config import DB_URI, get_dataset, read_info
from lancedb_bench.metrics import calculate_recall_at_k, compute_latency_stats

SERVER_URL = os.getenv("SERVER_URL", "http://localhost:8000")
WARMUP = 50


def run_suite(n_queries: int = 1000, k: int = 10, nprobes: int = 100, refine_factor: int = 20) -> None:
    ds = get_dataset()  # dataset from $DATASET; the server must serve the same one
    metric = read_info(ds)["metric"]
    with h5py.File(ds.path, "r") as f:
        queries = f["test"][:n_queries].astype(np.float32)
        truth = f["neighbors"][:n_queries]

    table = lancedb.connect(DB_URI).open_table(ds.table)

    def local(vec):
        return (
            table.search(vec).distance_type(metric).nprobes(nprobes).refine_factor(refine_factor)
            .limit(k).select(["id", "_distance"])
        )

    for vec in queries[:WARMUP]:
        local(vec).to_arrow()
    local_ms, local_ids = [], []
    for vec in queries:
        query = local(vec)
        t0 = time.perf_counter_ns()
        res = query.to_arrow()
        local_ms.append((time.perf_counter_ns() - t0) / 1e6)
        local_ids.append(res["id"].to_pylist())

    payload = {"k": k, "nprobes": nprobes, "refine_factor": refine_factor}
    total_ms, engine_ms, http_ids = [], [], []
    with httpx.Client(timeout=30.0) as client:
        for vec in queries[:WARMUP]:
            client.post(f"{SERVER_URL}/search", json={**payload, "vector": vec.tolist()}).raise_for_status()
        for vec in queries:
            body = {**payload, "vector": vec.tolist()}
            t0 = time.perf_counter_ns()
            resp = client.post(f"{SERVER_URL}/search", json=body)
            total_ms.append((time.perf_counter_ns() - t0) / 1e6)
            resp.raise_for_status()
            data = resp.json()
            engine_ms.append(data["engine_latency_ms"])
            http_ids.append(data["ids"])

    print(json.dumps({
        "parameters": {"dataset": ds.name, "n_queries": n_queries, "k": k, "nprobes": nprobes, "refine_factor": refine_factor},
        f"recall@{k}": {"in_process": calculate_recall_at_k(local_ids, truth, k),
                        "http": calculate_recall_at_k(http_ids, truth, k)},
        "in_process": compute_latency_stats(local_ms),
        "http_client_total": compute_latency_stats(total_ms),
        "http_server_engine": compute_latency_stats(engine_ms),
        "http_wrapper_overhead": compute_latency_stats([t - e for t, e in zip(total_ms, engine_ms)]),
    }, indent=2))


if __name__ == "__main__":
    run_suite()
