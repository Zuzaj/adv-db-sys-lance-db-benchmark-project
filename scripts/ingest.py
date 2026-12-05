"""DB side (run in the db image): create schema via ddl.py, stream DATA_DIR/<dataset>/train.csv in ~50,000-row batches,
and spot-check 10 seeded random ids against the CSV."""
import argparse
import itertools
import time

import lancedb
import numpy as np
import pyarrow as pa

from ddl import create_schema, make_schema
from lancedb_bench.config import DB_URI, LOAD_BATCH_ROWS, RANDOM_SEED, add_dataset_arg, select_datasets
from lancedb_bench.data import stream_vectors
from lancedb_bench.metrics import dir_size_mb

SPOT_CHECK_COUNT = 10


def ingest(db, ds) -> float:
    """Create schema and load train.csv in batches. Returns the loading time in seconds."""
    if not ds.train_path.exists():
        raise SystemExit(f"{ds.train_path} not found: run `docker compose run --rm download` or scripts/download.py --dataset {ds.name}")

    stream = stream_vectors(ds.train_path, batch_rows=LOAD_BATCH_ROWS)
    first = next(stream)
    dim = first[1].shape[1]
    schema = make_schema(dim)

    rows = 0
    rng = np.random.default_rng(RANDOM_SEED)
    reservoir: list[tuple[int, np.ndarray]] = []  # 10 seeded random rows kept for post-load verification

    def batches():
        nonlocal rows
        for ids, vecs in itertools.chain([first], stream):
            if not np.array_equal(ids, np.arange(rows, rows + len(ids))):
                raise ValueError(f"ids must be the 0-based row position (ground truth refers to them); the batch starting at row {rows} differs")
            for offset in range(len(ids)):
                seen = rows + offset
                if len(reservoir) < SPOT_CHECK_COUNT:
                    reservoir.append((int(ids[offset]), vecs[offset].copy()))
                else:
                    j = int(rng.integers(0, seen + 1))
                    if j < SPOT_CHECK_COUNT:
                        reservoir[j] = (int(ids[offset]), vecs[offset].copy())
            rows += len(ids)
            yield pa.RecordBatch.from_arrays(
                [pa.array(ids), pa.FixedSizeListArray.from_arrays(pa.array(vecs.ravel(), type=pa.float32()), dim)],
                schema=schema,
            )

    t0 = time.perf_counter()
    table = create_schema(db, ds, dim)
    table.add(batches())
    seconds = time.perf_counter() - t0

    assert table.count_rows() == rows, f"table has {table.count_rows()} rows, CSV had {rows}"
    for row_id, expected in reservoir:
        got = table.search().where(f"id = {row_id}").select(["vector"]).limit(1).to_arrow()
        assert np.array_equal(np.array(got["vector"][0].as_py(), dtype=np.float32), expected), f"vector mismatch for id {row_id}"

    print(f"{ds.name}: {rows} rows x {dim} dims into table {ds.table} in {seconds:.1f}s (table size {dir_size_mb(ds.table_dir):.0f} MB)")
    print(f"  checks passed: row count, ids are row positions, {len(reservoir)} seeded random vectors equal the CSV")
    return seconds


def main() -> None:
    parser = argparse.ArgumentParser()
    add_dataset_arg(parser)
    args = parser.parse_args()
    db = lancedb.connect(DB_URI)
    for ds in select_datasets(args.dataset):
        ingest(db, ds)


if __name__ == "__main__":
    main()
