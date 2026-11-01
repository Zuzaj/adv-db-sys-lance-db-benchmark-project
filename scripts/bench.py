"""Benchmark per CLAUDE.md section 6: warm-up, timed passes, recall@k, one CSV row per (configuration, k)."""
import argparse
import csv
import platform
import subprocess
import time

import h5py
import lancedb
import numpy as np
import psutil

from lancedb_bench.config import DB_URI, add_dataset_arg, get_dataset, read_info
from lancedb_bench.metrics import compute_latency_stats, get_dir_size_mb, get_peak_rss_mb

WARMUP = 200
PASSES = 3


def environment() -> dict:
    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""

    import lancedb as _l, numpy as _n, pyarrow as _p
    return {
        "machine": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "python": platform.python_version(),
        "lancedb": _l.__version__, "pyarrow": _p.__version__, "numpy": _n.__version__,
        "on_battery": getattr(psutil.sensors_battery(), "power_plugged", None) is False,
        "git_commit": git("rev-parse", "--short", "HEAD") + ("+dirty" if git("status", "--porcelain") else ""),
    }


def build_query(table, vec, metric: str, k: int, nprobes: int, refine: int, exact: bool):
    q = table.search(vec).distance_type(metric).limit(k).select(["id", "_distance"])
    return q.bypass_vector_index() if exact else q.nprobes(nprobes).refine_factor(refine)


def run_config(table, queries, truth, metric: str, k: int, nprobes: int, refine: int, exact: bool) -> dict:
    for vec in queries[:WARMUP]:
        build_query(table, vec, metric, k, nprobes, refine, exact).to_arrow()

    latencies_ms, recalls = [], []
    for p in range(PASSES):
        for i, vec in enumerate(queries):
            query = build_query(table, vec, metric, k, nprobes, refine, exact)
            t0 = time.perf_counter_ns()
            res = query.to_arrow()
            latencies_ms.append((time.perf_counter_ns() - t0) / 1e6)
            if p == 0:
                recalls.append(len(set(res["id"].to_pylist()) & set(truth[i, :k].tolist())) / k)

    return {
        "nprobes": nprobes, "refine_factor": refine, "exact": exact, "k": k,
        "recall": round(float(np.mean(recalls)), 4),
        **compute_latency_stats(latencies_ms),
        "n_samples": len(latencies_ms),
        "peak_rss_mb": get_peak_rss_mb(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    add_dataset_arg(parser)
    parser.add_argument("--nprobes", type=int, nargs="+", default=[20])
    parser.add_argument("--refine", type=int, nargs="+", default=[5])
    parser.add_argument("-k", type=int, nargs="+", default=[10, 100])
    parser.add_argument("--exact", action="store_true", help="also run the brute-force baseline")
    parser.add_argument("--out", default="bench.csv", help="CSV file name inside results/<dataset>/")
    args = parser.parse_args()

    ds = get_dataset(args.dataset)
    info = read_info(ds)
    metric = info["metric"]
    table = lancedb.connect(DB_URI).open_table(ds.table)
    with h5py.File(ds.path, "r") as f:
        queries = f["test"][:].astype(np.float32)
        truth = f["neighbors"][:]

    env = {"dataset": ds.name, "metric": metric, **environment()}
    env["db_size_mb"] = get_dir_size_mb(DB_URI)
    print("environment:", env)

    rows = []
    for k in args.k:
        if k > info["n_neighbors"]:
            print(f"skipping k={k}: ground truth only has {info['n_neighbors']} neighbors")
            continue
        for nprobes in args.nprobes:
            for refine in args.refine:
                row = run_config(table, queries, truth, metric, k, nprobes, refine, exact=False)
                rows.append(row)
                print(row, flush=True)
        if args.exact:
            row = run_config(table, queries, truth, metric, k, 0, 0, exact=True)
            rows.append(row)
            print(row, flush=True)

    ds.results_dir.mkdir(parents=True, exist_ok=True)
    path = ds.results_dir / args.out
    new_file = not path.exists()
    with open(path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]) + list(env))
        if new_file:
            writer.writeheader()
        for row in rows:
            writer.writerow({**row, **env})
    print(f"appended {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
