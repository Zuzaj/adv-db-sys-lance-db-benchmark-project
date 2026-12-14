"""HTTP wrapper around the embedded LanceDB database: the service of the db container.

Stateless service exposing:
  GET  /health     Docker healthcheck
  GET  /loaded     name of the dataset the single table `vectors` holds (or null)
  POST /load       `db load`: run scripts/populate.py for a dataset (replaces the table) and reopen it
  POST /clean      `db clean`: drop the table
  POST /measure/start, /measure/stop   cgroup CPU time and peak RAM of the container between the two calls (db test)
  GET  /info       versions, CPU/RAM, and current DB process RSS
  GET  /datasets   state of all registered datasets and indexes
  POST /reload     clear cached table handles so the latest versions are opened
  POST /search     single vector KNN search (raw float32 body -> ids + distances + internal db_ms), used by goal 1 and the benchmark
  POST /goal/{n}   run DB-side goals (2-12); parameters are already-read vectors/numbers (the client reads the input files)
"""
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import lancedb
import numpy as np
import psutil
import pyarrow
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from lancedb_bench.config import DB_URI, TABLE_NAME, clear_loaded, get_dataset, loaded_dataset, resolve_dataset_name
from lancedb_bench.goals import GOAL_FUNCTIONS, Context, InvalidParameters, NotReady, check_k_rows, search
from lancedb_bench.measure import Meter
from lancedb_bench.metrics import dir_size_mb
from lancedb_bench.spec import parse_params

app = FastAPI(title="LanceDB wrapper")
db = lancedb.connect(DB_URI)
meter = Meter()
_context: Context | None = None  # open table of the loaded dataset


def table_exists() -> bool:
    return TABLE_NAME in list(db.list_tables().tables)


def get_context(expected: str | None = None) -> Context:
    """The context of the loaded dataset. `expected` (optional) must name that dataset, else 409."""
    global _context
    loaded = loaded_dataset()
    if loaded is None or not table_exists():
        raise HTTPException(503, "no dataset loaded: run `db load <dataset>` first")
    if expected is not None and resolve_dataset_name(expected) != loaded:
        raise HTTPException(409, f"dataset {loaded!r} is loaded, not {resolve_dataset_name(expected)!r}: run `db load {expected}`")
    if _context is None or _context.ds.name != loaded:
        _context = Context.open(db, get_dataset(loaded))
    return _context


def forget() -> None:
    global _context
    _context = None


class GoalRequest(BaseModel):
    dataset: str | None = None  # optional safety check: must be the loaded dataset
    params: list[Any] = []


class LoadRequest(BaseModel):
    dataset: str
    reset: bool = False


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    proc = psutil.Process()
    rss_mb = round(proc.memory_info().rss / (1024 * 1024), 1)
    return {
        "lancedb": lancedb.__version__,
        "pyarrow": pyarrow.__version__,
        "python": platform.python_version(),
        "machine": platform.platform(),
        "cores": psutil.cpu_count(logical=True),
        "cores_allowed": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "rss_mb": rss_mb,
    }


@app.get("/loaded")
def loaded():
    return {"dataset": loaded_dataset() if table_exists() else None}


@app.get("/datasets")
def datasets():
    """State of the single table (opens a fresh handle, so it always shows the latest version)."""
    name = loaded_dataset()
    if name is None or not table_exists():
        return []
    ds = get_dataset(name)
    table = db.open_table(ds.table)
    return [{
        "dataset": name, "metric": ds.metric, "table": ds.table, "exists": True,
        "rows": table.count_rows(), "dim": table.schema.field("vector").type.list_size, "size_mb": dir_size_mb(ds.table_dir),
        "indexes": [
            {"name": i.name, "type": i.index_type, "columns": list(i.columns), "num_unindexed_rows": i.num_unindexed_rows,
             "size_mb": round(i.size_bytes / (1024 * 1024), 1), "metric": (i.index_details or {}).get("metric_type")}
            for i in table.list_indices()
        ],
    }]


@app.post("/load")
def load(req: LoadRequest):
    """`db load`: create the table, fill it with train.csv, build the indexes (scripts/populate.py in a child process, so the
    container's CPU/RAM counters see all of it). Skipped when the dataset is already loaded, unless reset."""
    try:
        ds = get_dataset(req.dataset)
    except SystemExit as exc:
        raise HTTPException(422, str(exc))
    if not req.reset and loaded_dataset() == ds.name and table_exists():
        ctx = get_context()
        return {"dataset": ds.name, "rows": ctx.rows, "dim": ctx.dim, "skipped": True}
    script = Path("scripts/populate.py")
    if not script.exists():
        script = Path(__file__).resolve().parents[2] / "scripts" / "populate.py"
    forget()
    proc = subprocess.run(
        [sys.executable, str(script), "--dataset", ds.name, "--skip-recall-check", "--no-reload"],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise HTTPException(500, f"load of {ds.name} failed:\n{(proc.stdout + proc.stderr)[-2000:]}")
    ctx = get_context()
    return {"dataset": ds.name, "rows": ctx.rows, "dim": ctx.dim, "skipped": False}


@app.post("/clean")
def clean():
    """`db clean`: empty the table and drop it from the database."""
    forget()
    clear_loaded()
    dropped = table_exists()
    if dropped:
        db.drop_table(TABLE_NAME)
    return {"dropped": TABLE_NAME if dropped else None}


@app.post("/measure/start")
def measure_start():
    meter.start()
    return {"source": meter.source}


@app.post("/measure/stop")
def measure_stop():
    return meter.stop()


@app.post("/reload")
def reload():
    """Forget the cached table handle; the next goal reopens the latest version."""
    forget()
    return {"status": "reloaded"}


@app.post("/search")
async def search_single(k: int, nprobes: int, request: Request, dataset: str | None = None):
    """Run one vector KNN search from raw float32 request bytes; returns ids, distances and internal db_ms."""
    body = await request.body()
    vec = np.frombuffer(body, dtype=np.float32)
    for attempt in (1, 2):
        ctx = get_context(dataset)
        try:
            check_k_rows(ctx, k)
        except InvalidParameters as exc:
            raise HTTPException(422, str(exc))
        if vec.size != ctx.dim:
            raise HTTPException(422, f"expected vector of {ctx.dim} float32 values ({ctx.dim * 4} bytes), got {vec.size}")
        try:
            t0 = time.perf_counter_ns()
            res = search(ctx, vec, k, nprobes=nprobes)
            db_ms = (time.perf_counter_ns() - t0) / 1e6
            return {"ids": res["id"].to_pylist(), "distances": res["_distance"].to_pylist(), "db_ms": db_ms}
        except Exception:
            if attempt == 2:
                raise
            forget()


@app.post("/goal/{goal}")
def run_goal(goal: int, req: GoalRequest):
    """Run one DB-side goal. 422: invalid parameters, 409: missing precondition, 503: no table."""
    if goal == 1:
        raise HTTPException(422, "goal 1 (ground truth check) runs from the client via POST /search")
    try:
        values = parse_params(goal, req.params)
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    for attempt in (1, 2):
        ctx = get_context(req.dataset)
        try:
            return GOAL_FUNCTIONS[goal](ctx, *values)
        except InvalidParameters as exc:
            raise HTTPException(422, str(exc))
        except NotReady as exc:
            raise HTTPException(409, str(exc))
        except Exception:
            if attempt == 2:
                raise
            forget()  # stale handle (table rebuilt or old versions cleaned up): reopen once
