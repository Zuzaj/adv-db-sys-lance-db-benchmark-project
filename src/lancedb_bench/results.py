"""The two shared result files of the class baseline (section 7), written to RESULTS_DIR (/results):

  build.csv   one row per populate run
  search.csv  one row per (dataset, k, accuracy setting) of the benchmark goal (db 1)
"""
import csv
import os
import platform
import time
from importlib.metadata import version

import psutil

from lancedb_bench.config import GROUP, RESULTS_DIR, SYSTEM

ENV_COLUMNS = ["group", "system", "version", "dataset"]
BUILD_COLUMNS = ENV_COLUMNS + [
    "ingest_s", "index_s", "index_type", "db_mb", "index_mb",
    "peak_mem_mb", "cpu", "cores", "ram_gb", "date",
]
SEARCH_COLUMNS = ENV_COLUMNS + [
    "k", "setting_name", "setting_value", "recall",
    "p50_ms", "p95_ms", "p99_ms", "db_p50_ms", "db_p95_ms", "db_p99_ms",
]


def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def identity(dataset: str, db_version: str | None = None) -> dict:
    return {"group": GROUP, "system": SYSTEM, "version": db_version or version("lancedb"), "dataset": dataset}


def machine() -> dict:
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return {"cpu": cpu_model(), "cores": cores, "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
            "date": time.strftime("%Y-%m-%d")}


def append_rows(name: str, columns: list[str], rows: list[dict]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / name
    new_file = not path.exists()
    with open(path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


def set_last_value(name: str, dataset: str, column: str, value) -> bool:
    """Fill `column` in the latest row of `dataset` (preserving the file's existing header). Returns False if not found."""
    path = RESULTS_DIR / name
    if not path.exists():
        return False
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or BUILD_COLUMNS)
        rows = list(reader)
    if column not in fieldnames:
        fieldnames.append(column)
    for row in reversed(rows):
        if row["dataset"] == dataset:
            row[column] = value
            break
    else:
        return False
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return True
