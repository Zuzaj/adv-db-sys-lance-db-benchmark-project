"""DB side (run in the db image): build the IVF_PQ vector index and BTree on id via ddl.py (part 2)."""
import argparse

import lancedb

from ddl import create_indexes
from lancedb_bench.config import DB_URI, add_dataset_arg, select_datasets


def build(db, ds, partitions: int | None = None, sub_vectors: int | None = None) -> tuple[float, str, float]:
    """Build the vector index and the id index, then optimize. Returns (index_s, index_type, index_mb)."""
    return create_indexes(db, ds, partitions, sub_vectors)


def main() -> None:
    parser = argparse.ArgumentParser()
    add_dataset_arg(parser)
    parser.add_argument("--partitions", type=int, help="default: see config.INDEX_PARAMS and index_defaults")
    parser.add_argument("--sub-vectors", type=int, help="default: see config.INDEX_PARAMS and index_defaults")
    args = parser.parse_args()
    db = lancedb.connect(DB_URI)
    for ds in select_datasets(args.dataset):
        build(db, ds, args.partitions, args.sub_vectors)


if __name__ == "__main__":
    main()
