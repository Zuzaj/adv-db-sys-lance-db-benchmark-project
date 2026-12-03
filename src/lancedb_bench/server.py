"""HTTP wrapper around the embedded LanceDB database: the service of the db container.

Stateless service exposing:
  GET  /health     Docker healthcheck
  GET  /info       versions, CPU/RAM, and current DB process RSS
  GET  /datasets   state of all registered datasets and indexes
  POST /reload     clear cached table handles so the latest versions are opened
  POST /search     single vector KNN search (raw float32 body -> ids + internal db_ms), used by client-timed Goal 1
  POST /goal/{n}   run DB-side goals (2-7, 10-11, 13-14, 17)
"""
import os
import platform
import time
from typing import Any

import lancedb
import numpy as np
import psutil
import pyarrow
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from lancedb_bench.config import DATASETS, DB_URI, get_dataset
from lancedb_bench.goals import GOAL_FUNCTIONS, Context, InvalidParameters, NotReady, search
from lancedb_bench.metrics import dir_size_mb
from lancedb_bench.spec import parse_params

app = FastAPI(title="LanceDB wrapper")
db = lancedb.connect(DB_URI)
_contexts: dict[str, Context] = {}  # dataset name -> open table and its facts


def table_exists(name: str) -> bool:
    return get_dataset(name).table in list(db.list_tables().tables)


def get_context(name: str) -> Context:
    if name not in DATASETS:
        raise HTTPException(422, f"unknown dataset {name!r}; known: {', '.join(DATASETS)}")
    if name not in _contexts:
        if not table_exists(name):
            raise HTTPException(503, f"table for {name!r} not found: run `docker compose run --rm populate` with DATASET={name}")
        _contexts[name] = Context.open(db, get_dataset(name))
    return _contexts[name]


class GoalRequest(BaseModel):
    dataset: str
    params: list[Any] = []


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


@app.get("/datasets")
def datasets():
    """State of every known dataset in this database (opens fresh handles, so it always shows the latest version)."""
    out = []
    for name in DATASETS:
        ds = get_dataset(name)
        entry = {"dataset": name, "metric": ds.metric, "table": ds.table, "exists": table_exists(name)}
        if entry["exists"]:
            table = db.open_table(ds.table)
            entry["rows"] = table.count_rows()
            entry["dim"] = table.schema.field("vector").type.list_size
            entry["size_mb"] = dir_size_mb(ds.table_dir)
            entry["indexes"] = [
                {"name": i.name, "type": i.index_type, "columns": list(i.columns), "num_unindexed_rows": i.num_unindexed_rows,
                 "size_mb": round(i.size_bytes / (1024 * 1024), 1), "metric": (i.index_details or {}).get("metric_type")}
                for i in table.list_indices()
            ]
        out.append(entry)
    return out


@app.post("/reload")
def reload():
    """Forget cached table handles; the next goal reopens the latest version."""
    _contexts.clear()
    return {"status": "reloaded"}


@app.post("/search")
async def search_single(dataset: str, k: int, nprobes: int, request: Request):
    """Run one vector KNN search from raw float32 request bytes; returns ids and internal db_ms."""
    body = await request.body()
    vec = np.frombuffer(body, dtype=np.float32)
    for attempt in (1, 2):
        ctx = get_context(dataset)
        try:
            ctx.check_k(k)
        except InvalidParameters as exc:
            raise HTTPException(422, str(exc))
        if vec.size != ctx.dim:
            raise HTTPException(422, f"expected vector of {ctx.dim} float32 values ({ctx.dim * 4} bytes), got {vec.size}")
        try:
            t0 = time.perf_counter_ns()
            res = search(ctx, vec, k, nprobes=nprobes)
            db_ms = (time.perf_counter_ns() - t0) / 1e6
            return {"ids": res["id"].to_pylist(), "db_ms": db_ms}
        except Exception:
            if attempt == 2:
                raise
            _contexts.pop(dataset, None)


@app.post("/goal/{goal}")
def run_goal(goal: int, req: GoalRequest):
    """Run one DB-side goal. 422: invalid parameters, 409: missing precondition, 503: no table."""
    if goal == 1:
        raise HTTPException(422, "goal 1 (benchmark) runs from the client via POST /search")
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
            _contexts.pop(req.dataset, None)  # stale handle (table rebuilt or old versions cleaned up): reopen once
