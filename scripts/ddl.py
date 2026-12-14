"""DDL for LanceDB, in two marked parts used by scripts/load.py (`db load`):

  Part 1 (schema, before loading):  the Arrow schema (id: int64, vector: fixed_size_list<float32>[dim]) and an empty table.
  Part 2 (after loading):           no index (exact flat scan, see below); compact the table and clean old versions.
"""
import time
from datetime import timedelta

import pyarrow as pa

from lancedb_bench.metrics import dir_size_mb


# ==============================================================================
# PART 1: SCHEMA (run before loading)
# ==============================================================================

def make_schema(dim: int) -> pa.Schema:
    return pa.schema([
        pa.field("id", pa.int64()),
        pa.field("vector", pa.list_(pa.float32(), dim)),
    ])


def create_schema(db, ds, dim: int):
    """Drop and recreate the empty table with the baseline schema (id int64, vector float32[dim])."""
    schema = make_schema(dim)
    return db.create_table(ds.table, schema=schema, mode="overwrite")


# ==============================================================================
# PART 2: AFTER LOADING (no index)
# ==============================================================================
# Agreed indexing rule: a technology that can run its queries without an index runs all of them without one. LanceDB
# searches an unindexed table by an exact flat scan, so there is NO vector index (and no scalar index) here: every query
# returns the exact answer and is checked directly against the ground truth. Part 2 only compacts the table and drops old
# versions so the on-disk size is the live size.

def finalize_table(db, ds) -> tuple[float, str, float]:
    """Compact the loaded table and drop old versions. Returns (seconds, index_type, index_mb) = (.., "none", 0.0)."""
    table = db.open_table(ds.table)
    start = time.perf_counter()
    print(f"{ds.name}: {table.count_rows()} rows, dim {table.schema.field('vector').type.list_size}, metric {ds.metric}; "
          f"table size before optimize {dir_size_mb(ds.table_dir):.0f} MB; no index is created (exact flat scan)")
    table.optimize(cleanup_older_than=timedelta(0))  # drops old versions so disk size is the live size
    seconds = time.perf_counter() - start
    leftover = table.list_indices()
    if leftover:
        raise SystemExit(f"unexpected indexes on {ds.table}: {[i.name for i in leftover]}")
    print(f"  table size after optimize: {dir_size_mb(ds.table_dir):.0f} MB; took {seconds:.1f}s")
    print("  the running server keeps old table handles until POST /reload (the server forgets its handle after `db load`)")
    return seconds, "none", 0.0
