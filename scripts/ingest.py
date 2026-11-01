"""Stream `train` from the dataset's HDF5 file into its LanceDB table, then check row count and stored vectors."""
import argparse
import time

import h5py
import lancedb
import numpy as np
import pyarrow as pa

from lancedb_bench.config import DB_URI, add_dataset_arg, get_dataset, read_info
from lancedb_bench.metrics import get_dir_size_mb, get_peak_rss_mb

BATCH_SIZE = 50_000
N_SPOT_CHECKS = 5


def main() -> None:
    parser = argparse.ArgumentParser()
    add_dataset_arg(parser)
    ds = get_dataset(parser.parse_args().dataset)
    info = read_info(ds)
    n_rows, dim = info["n"], info["dim"]

    with h5py.File(ds.path, "r") as f:
        train = f["train"]
        schema = pa.schema([
            pa.field("id", pa.int64()),
            pa.field("vector", pa.list_(pa.float32(), dim)),  # float32 even for uint8 sources: uint8 cannot be indexed
        ])

        def batches():
            for start in range(0, n_rows, BATCH_SIZE):
                end = min(start + BATCH_SIZE, n_rows)
                vecs = train[start:end].astype(np.float32)
                yield pa.RecordBatch.from_arrays(
                    [
                        pa.array(np.arange(start, end, dtype=np.int64)),
                        pa.FixedSizeListArray.from_arrays(pa.array(vecs.ravel(), type=pa.float32()), dim),
                    ],
                    schema=schema,
                )

        db = lancedb.connect(DB_URI)
        t0 = time.perf_counter()
        table = db.create_table(ds.table, data=batches(), schema=schema, mode="overwrite")
        ingest_s = time.perf_counter() - t0

        print(f"{ds.name}: ingested {table.count_rows()} rows x {dim} dims into table {ds.table} in {ingest_s:.1f}s")
        print(f"peak RSS: {get_peak_rss_mb():.0f} MB, db size: {get_dir_size_mb(DB_URI):.0f} MB")

        assert table.count_rows() == n_rows, f"row count {table.count_rows()} != {n_rows}"

        rng = np.random.default_rng(42)
        for row_id in rng.choice(n_rows, N_SPOT_CHECKS, replace=False).tolist():
            got = table.search().where(f"id = {row_id}").select(["vector"]).limit(1).to_arrow()
            stored = np.array(got["vector"][0].as_py(), dtype=np.float32)
            assert np.array_equal(stored, train[row_id].astype(np.float32)), f"vector mismatch for id {row_id}"
        print(f"row count and {N_SPOT_CHECKS} random stored vectors match the file")


if __name__ == "__main__":
    main()
