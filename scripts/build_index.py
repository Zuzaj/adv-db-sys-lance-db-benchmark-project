"""Build the IVF_PQ vector index (metric from the dataset) and a BTree on id, then optimize and report sizes."""
import argparse
import time

import lancedb
from lancedb.index import BTree, IvfPq

from lancedb_bench.config import DB_URI, add_dataset_arg, get_dataset, index_defaults, read_info
from lancedb_bench.metrics import get_dir_size_mb, get_peak_rss_mb


def main() -> None:
    parser = argparse.ArgumentParser()
    add_dataset_arg(parser)
    parser.add_argument("--partitions", type=int, help="default: see config.index_defaults")
    parser.add_argument("--sub-vectors", type=int, help="default: see config.index_defaults")
    args = parser.parse_args()

    ds = get_dataset(args.dataset)
    info = read_info(ds)
    default_partitions, default_sub_vectors = index_defaults(info["n"], info["dim"])
    partitions = args.partitions or default_partitions
    sub_vectors = args.sub_vectors or default_sub_vectors
    if info["dim"] % sub_vectors:
        raise SystemExit(f"num_sub_vectors={sub_vectors} must divide dim={info['dim']}")

    table = lancedb.connect(DB_URI).open_table(ds.table)
    print(f"{ds.name}: {info['n']} rows, dim {info['dim']}, metric {info['metric']}")
    print(f"size before index: {get_dir_size_mb(DB_URI):.0f} MB")

    t0 = time.perf_counter()
    table.create_index(
        "vector",
        config=IvfPq(distance_type=info["metric"], num_partitions=partitions, num_sub_vectors=sub_vectors),
        replace=True,
    )
    print(f"IVF_PQ built in {time.perf_counter() - t0:.1f}s (partitions={partitions}, sub_vectors={sub_vectors})")

    t0 = time.perf_counter()
    table.create_index("id", config=BTree(), replace=True)
    print(f"BTree on id built in {time.perf_counter() - t0:.1f}s")

    print(f"size after index, before optimize: {get_dir_size_mb(DB_URI):.0f} MB")
    table.optimize()
    print(f"size after optimize: {get_dir_size_mb(DB_URI):.0f} MB")
    print(f"peak RSS: {get_peak_rss_mb():.0f} MB")
    print(table.list_indices())


if __name__ == "__main__":
    main()
