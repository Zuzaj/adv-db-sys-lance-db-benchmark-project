"""SIDE EXPERIMENT: HTTP wrapper around the embedded LanceDB table, to measure wrapper overhead.

Not part of the main benchmark path. Needs the optional `server` extra (`uv sync --extra server`).
"""
import time
from contextlib import asynccontextmanager

import lancedb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from lancedb_bench.config import DB_URI, get_dataset, read_info

db_state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    ds = get_dataset()  # dataset from $DATASET
    db = lancedb.connect(DB_URI)
    if ds.table in db.list_tables().tables:
        db_state["table"] = db.open_table(ds.table)
        db_state["metric"] = read_info(ds)["metric"]
    yield
    db_state.clear()


app = FastAPI(title="LanceDB Benchmark Wrapper", lifespan=lifespan)


class KNNRequest(BaseModel):
    vector: list[float]
    k: int = 10
    nprobes: int = 100
    refine_factor: int | None = None
    bypass_index: bool = False


@app.post("/search")
def search(req: KNNRequest):
    table = db_state.get("table")
    if table is None:
        raise HTTPException(status_code=503, detail="Table not found, run the ingest and index scripts first.")

    q = table.search(req.vector).distance_type(db_state["metric"]).limit(req.k).select(["id", "_distance"])
    if req.bypass_index:
        q = q.bypass_vector_index()
    else:
        q = q.nprobes(req.nprobes)
        if req.refine_factor is not None:
            q = q.refine_factor(req.refine_factor)

    t0 = time.perf_counter_ns()
    res = q.to_arrow()
    engine_ms = (time.perf_counter_ns() - t0) / 1e6

    return {"engine_latency_ms": engine_ms, "ids": res["id"].to_pylist(), "distances": res["_distance"].to_pylist()}
