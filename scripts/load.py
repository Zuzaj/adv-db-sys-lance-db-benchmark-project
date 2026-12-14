"""DB side, the script behind `db load` (the server runs it in a child process): load one dataset into the single table.

Create the schema, stream DATA_DIR/<dataset>/train.csv in ~50,000-row batches, compact the table. There is NO index: LanceDB
searches an unindexed table by an exact flat scan, and the agreed rule is that a technology that can run without an index
runs all queries without one. All datasets share one table (`vectors`): loading a dataset replaces the previous one, and
`<DB_URI>/loaded_dataset.txt` records which dataset it holds.

  python scripts/load.py --dataset cohere        (natively, with `uv sync --extra db`)
"""
import argparse
import sys

import lancedb
from ddl import finalize_table
from ingest import ingest

from lancedb_bench.config import DB_URI, add_dataset_arg, clear_loaded, select_datasets, set_loaded


def load(db, ds) -> None:
    clear_loaded()  # the table is replaced: until this finishes, nothing is "loaded"
    ingest(db, ds)
    finalize_table(db, ds)
    set_loaded(ds.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataset_arg(parser)
    args = parser.parse_args()
    db = lancedb.connect(DB_URI)
    failed = []
    for ds in select_datasets(args.dataset):
        try:
            load(db, ds)
        except (Exception, SystemExit) as exc:  # ingest stops with SystemExit on a missing file
            print(f"{ds.name}: FAILED: {exc}")
            failed.append(ds.name)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
