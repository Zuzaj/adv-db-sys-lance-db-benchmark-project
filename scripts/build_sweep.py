"""Index build sweep, one factor at a time, then query each index with a few nprobes/refine settings.

Relative to the reference (config.index_defaults; 512 partitions / 25 sub-vectors for glove-200):
partitions x0.5 and x2, sub-vectors x2 and x4 (skipped when they do not divide the dimension).
The reference is built 3 times and ends the run, so the database is left on the reference index.
"""
import argparse
import csv
import time
from datetime import timedelta

import h5py
import lancedb
import numpy as np
from lancedb.index import IvfPq

from bench import environment, run_config
from lancedb_bench.config import DB_URI, add_dataset_arg, get_dataset, index_defaults, read_info
from lancedb_bench.metrics import get_dir_size_mb

QUERY_SETTINGS = [(20, 20), (100, 20), (20, 100), (100, 100)]  # (nprobes, refine_factor)
K = 10


def build(table, metric: str, partitions: int, sub_vectors: int) -> tuple[float, float, float]:
    t0 = time.perf_counter()
    table.create_index(
        "vector",
        config=IvfPq(distance_type=metric, num_partitions=partitions, num_sub_vectors=sub_vectors),
        replace=True,
    )
    build_s = time.perf_counter() - t0
    table.optimize(cleanup_older_than=timedelta(0))
    index_mb = next(i.size_bytes for i in table.list_indices() if i.name == "vector_idx") / (1024 * 1024)
    return build_s, index_mb, get_dir_size_mb(DB_URI)


def main() -> None:
    parser = argparse.ArgumentParser()
    add_dataset_arg(parser)
    ds = get_dataset(parser.parse_args().dataset)
    info = read_info(ds)
    metric, dim = info["metric"], info["dim"]
    ref_p, ref_s = index_defaults(info["n"], dim)

    configs = [(max(1, ref_p // 2), ref_s, 1), (ref_p * 2, ref_s, 1)]
    configs += [(ref_p, s, 1) for s in (ref_s * 2, ref_s * 4) if dim % s == 0]
    configs += [(ref_p, ref_s, r) for r in (1, 2, 3)]

    table = lancedb.connect(DB_URI).open_table(ds.table)
    with h5py.File(ds.path, "r") as f:
        queries = f["test"][:].astype(np.float32)
        truth = f["neighbors"][:]

    env = {"dataset": ds.name, "metric": metric, **environment()}
    print("environment:", env)
    rows = []
    for partitions, sub_vectors, repeat in configs:
        build_s, index_mb, db_mb = build(table, metric, partitions, sub_vectors)
        info_row = {
            "partitions": partitions, "sub_vectors": sub_vectors, "repeat": repeat,
            "build_s": round(build_s, 1), "index_mb": round(index_mb, 1), "db_mb": round(db_mb, 1),
        }
        print(info_row, flush=True)
        if repeat > 1:
            rows.append(info_row)  # repeat builds: timing only
            continue
        for nprobes, refine in QUERY_SETTINGS:
            row = {**info_row, **run_config(table, queries, truth, metric, K, nprobes, refine, exact=False)}
            rows.append(row)
            print({k: row[k] for k in ("nprobes", "refine_factor", "recall", "p50_ms", "qps")}, flush=True)

    ds.results_dir.mkdir(parents=True, exist_ok=True)
    path = ds.results_dir / "build_sweep.csv"
    fields = list(dict.fromkeys(key for row in rows for key in row)) + list(env)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, **env})
    print(f"wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
