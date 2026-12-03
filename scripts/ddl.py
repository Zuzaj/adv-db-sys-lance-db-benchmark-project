"""DDL for LanceDB (Common Baseline section 5): one file with two marked parts.

  Part 1 (schema, run before loading):  define the Arrow schema (id: int64, vector: fixed_size_list<float32>[dim])
                                        and drop/recreate an empty table.
  Part 2 (index, run after loading):    build IVF_PQ on `vector` and BTree on `id`, then optimize & clean old versions.

Standalone usage:
  python scripts/ddl.py --part schema --dataset cohere-small-100k
  python scripts/ddl.py --part index  --dataset cohere-small-100k [--partitions N] [--sub-vectors M]
"""
import argparse
import json
import time
from datetime import timedelta

import lancedb
import pyarrow as pa
from lancedb.index import BTree, IvfPq

from lancedb_bench.config import DB_URI, add_dataset_arg, index_params, select_datasets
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
# PART 2: INDEXES (run after loading)
# ==============================================================================

def create_indexes(db, ds, partitions: int | None = None, sub_vectors: int | None = None) -> tuple[float, str, float]:
    """Build IVF_PQ on `vector` and BTree on `id`, then optimize and drop old table versions.
    Returns (index_s, index_type, index_mb)."""
    table = db.open_table(ds.table)
    n, dim = table.count_rows(), table.schema.field("vector").type.list_size
    default_partitions, default_sub_vectors = index_params(ds.name, n, dim)
    partitions, sub_vectors = partitions or default_partitions, sub_vectors or default_sub_vectors
    if dim % sub_vectors:
        raise SystemExit(f"num_sub_vectors={sub_vectors} must divide dim={dim}")

    start = time.perf_counter()
    print(f"{ds.name}: {n} rows, dim {dim}, metric {ds.metric}; table size before index {dir_size_mb(ds.table_dir):.0f} MB")
    t0 = time.perf_counter()
    table.create_index(
        "vector",
        config=IvfPq(distance_type=ds.metric, num_partitions=partitions, num_sub_vectors=sub_vectors),
        replace=True,
    )
    print(f"  IVF_PQ built in {time.perf_counter() - t0:.1f}s (partitions={partitions}, sub_vectors={sub_vectors})")
    t0 = time.perf_counter()
    table.create_index("id", config=BTree(), replace=True)
    print(f"  BTree on id built in {time.perf_counter() - t0:.1f}s")

    table.optimize(cleanup_older_than=timedelta(0))  # drops old versions so disk size is the live size
    seconds = time.perf_counter() - start
    indices = table.list_indices()
    index_mb = round(sum(i.size_bytes for i in indices) / (1024 * 1024), 2)
    index_type = f"IVF_PQ(p={partitions},pq={sub_vectors})"
    print(f"  table size after optimize: {dir_size_mb(ds.table_dir):.0f} MB (indexes {index_mb} MB); took {seconds:.1f}s")
    for i in indices:
        print(f"  index {i.name}: {i.index_type}, {i.size_bytes / 1048576:.1f} MB, indexed rows {i.num_indexed_rows}")
    print("  the running server keeps old table handles until POST /reload (populate.py calls it)")
    return seconds, index_type, index_mb


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", choices=["schema", "index"], required=True, help="DDL part to execute")
    add_dataset_arg(parser)
    parser.add_argument("--dim", type=int, help="vector dimension for --part schema (default: read from manifest.json)")
    parser.add_argument("--partitions", type=int, help="IVF partitions for --part index")
    parser.add_argument("--sub-vectors", type=int, help="PQ sub-vectors for --part index")
    args = parser.parse_args()

    db = lancedb.connect(DB_URI)
    for ds in select_datasets(args.dataset):
        if args.part == "schema":
            dim = args.dim
            if dim is None:
                if not ds.manifest_path.exists():
                    raise SystemExit(f"{ds.manifest_path} not found: pass --dim explicitly")
                dim = json.loads(ds.manifest_path.read_text())["dimension"]
            create_schema(db, ds, dim)
            print(f"{ds.name}: recreated empty table {ds.table} (dim={dim})")
        else:
            create_indexes(db, ds, args.partitions, args.sub_vectors)


if __name__ == "__main__":
    main()
