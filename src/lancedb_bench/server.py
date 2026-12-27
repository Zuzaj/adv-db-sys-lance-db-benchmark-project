"""HTTP wrapper around the embedded LanceDB database: the service of the db container.

Stateless service exposing:
  GET  /health     container healthcheck
  GET  /loaded     name of the dataset the single table `vectors` holds (or null)
  POST /load       `db load`: run scripts/load.py for a dataset (replaces the table) and reopen it
  POST /clean      `db clean`: drop the table
  POST /measure/start, /measure/stop   cgroup CPU time and peak RAM of the container between the two calls (db test)
  POST /search     single vector KNN search (raw float32 body -> ids + distances + internal db_ms), used by query 1
  POST /goal/{n}   run DB-side goals (2-12); parameters are already-read vectors/numbers (the client reads the input files)
"""
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import lancedb
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from lancedb_bench.config import DB_URI, TABLE_NAME, clear_loaded, get_dataset, loaded_dataset
from lancedb_bench.goals import GOAL_FUNCTIONS, Context, InvalidParameters, NotReady, check_k_rows, search
from lancedb_bench.measure import Meter, cgroup_limits
from lancedb_bench.metrics import dir_size_mb
from lancedb_bench.spec import parse_params

app = FastAPI(title="LanceDB wrapper")
db = lancedb.connect(DB_URI)
meter = Meter()
_context: Context | None = None  # open table of the loaded dataset


def table_exists() -> bool:
    return TABLE_NAME in list(db.list_tables().tables)


def get_context() -> Context:
    """The context of the loaded dataset (503 if nothing is loaded)."""
    global _context
    loaded = loaded_dataset()
    if loaded is None or not table_exists():
        raise HTTPException(503, "no dataset loaded: run `db load <dataset>` first")
    if _context is None or _context.ds.name != loaded:
        _context = Context.open(db, get_dataset(loaded))
    return _context


def forget() -> None:
    global _context
    _context = None


class GoalRequest(BaseModel):
    params: list[Any] = []


class LoadRequest(BaseModel):
    dataset: str
    reset: bool = False


@app.get("/health")
def health():
    return {"status": "ok", "limits": cgroup_limits()}


@app.get("/disk")
def disk():
    return {"disk_mb": dir_size_mb(DB_URI)}


@app.get("/loaded")
def loaded():
    return {"dataset": loaded_dataset() if table_exists() else None}


@app.post("/load")
def load(req: LoadRequest):
    """`db load`: create the table, fill it with train.csv, compact it, with no index (scripts/load.py in a child process, so the
    container's CPU/RAM counters see all of it). Skipped when the dataset is already loaded, unless reset."""
    try:
        ds = get_dataset(req.dataset)
    except SystemExit as exc:
        raise HTTPException(422, str(exc))
    if not req.reset and loaded_dataset() == ds.name and table_exists():
        ctx = get_context()
        return {"dataset": ds.name, "rows": ctx.rows, "dim": ctx.dim, "disk_mb": dir_size_mb(DB_URI), "skipped": True}
    script = Path("scripts/load.py")
    if not script.exists():
        script = Path(__file__).resolve().parents[2] / "scripts" / "load.py"
    forget()
    proc = subprocess.run(
        [sys.executable, str(script), "--dataset", ds.name],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise HTTPException(500, f"load of {ds.name} failed:\n{(proc.stdout + proc.stderr)[-2000:]}")
    ctx = get_context()
    return {"dataset": ds.name, "rows": ctx.rows, "dim": ctx.dim, "disk_mb": dir_size_mb(DB_URI), "skipped": False}


@app.post("/clean")
def clean():
    """`db clean`: record final pre-clean disk size, then empty the table and drop it from the database."""
    disk_mb = dir_size_mb(DB_URI)
    forget()
    clear_loaded()
    dropped = table_exists()
    if dropped:
        db.drop_table(TABLE_NAME)
    return {"dropped": TABLE_NAME if dropped else None, "disk_mb": disk_mb}


@app.post("/measure/start")
def measure_start():
    meter.start()
    return {"source": meter.source, "measure_ram": meter.measure_ram}


@app.post("/measure/stop")
def measure_stop():
    return meter.stop()


@app.post("/search")
async def search_single(k: int, request: Request):
    """Run one vector KNN search from raw float32 request bytes; returns ids, distances and internal db_ms."""
    body = await request.body()
    vec = np.frombuffer(body, dtype=np.float32)
    for attempt in (1, 2):
        ctx = get_context()
        try:
            check_k_rows(ctx, k)
        except InvalidParameters as exc:
            raise HTTPException(422, str(exc))
        if vec.size != ctx.dim:
            raise HTTPException(422, f"expected vector of {ctx.dim} float32 values ({ctx.dim * 4} bytes), got {vec.size}")
        try:
            t0 = time.perf_counter_ns()
            res = search(ctx, vec, k)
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
        ctx = get_context()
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
