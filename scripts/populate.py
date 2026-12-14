"""DB side: upload everything into the database in one command (`docker compose run --rm populate`).

For each dataset, in the order of the baseline (section 6): create schema, load train.csv in ~50,000-row batches,
build the vector index and id index, check. Records ingest_s (loading), index_s (indexing + optimize), index_type,
db_mb, index_mb, and peak_mem_mb (RSS sampled every 100 ms) in /results/build.csv, and checks that the index reaches
recall@10 >= 0.95 at some nprobes setting (baseline section 3).

Dataset: $DATASET (default glove-200-angular), or `--dataset NAME`, or `all` (5 baseline datasets).
Continues with the next dataset if one fails and exits with 1 at the end.
At the end it asks the running server (SERVER_URL) to reopen its table. All datasets share one table (`vectors`): loading a
dataset replaces the previous one. `db load <dataset>` runs this script inside the db container (with --skip-recall-check).
"""
import argparse
import sys
import urllib.request

import lancedb

from build_index import build
from ingest import ingest
from lancedb_bench import results
from lancedb_bench.config import DB_URI, NPROBES_SETTINGS, SERVER_URL, add_dataset_arg, clear_loaded, select_datasets, set_loaded
from lancedb_bench.data import read_ground_truth, read_queries
from lancedb_bench.goals import RECALL_TARGET, Context, run_setting
from lancedb_bench.metrics import PeakRss, dir_size_mb

RECALL_CHECK_QUERIES = 200


def check_index_recall(db, ds) -> None:
    """The index must reach recall@10 >= 0.95 at some nprobes setting; otherwise tune it and measure again."""
    ctx = Context.open(db, ds)
    queries = read_queries(ds.test_path, RECALL_CHECK_QUERIES)[1]
    truth = read_ground_truth(ds.truth_path, len(queries))[0]
    recalls = {n: run_setting(ctx, queries, truth, 10, n, warmup=0, passes=1)[0] for n in NPROBES_SETTINGS}
    print("  index recall@10 on {} test queries: ".format(len(queries)) + ", ".join(f"nprobes={n}: {r}" for n, r in recalls.items()))
    if max(recalls.values()) < RECALL_TARGET:
        print(f"  WARNING: no setting reaches recall@10 >= {RECALL_TARGET}: tune the index (--partitions, --sub-vectors) and populate again")


def populate(db, ds, partitions: int | None, sub_vectors: int | None, recall_check: bool = True) -> None:
    clear_loaded()  # the table is replaced: until this finishes, nothing is "loaded"
    with PeakRss() as peak:
        ingest_s = ingest(db, ds)
        index_s, index_type, index_mb = build(db, ds, partitions, sub_vectors)
    set_loaded(ds.name)
    if recall_check:
        check_index_recall(db, ds)
    row = {
        **results.identity(ds.name),
        "ingest_s": round(ingest_s, 2),
        "index_s": round(index_s, 2),
        "index_type": index_type,
        "db_mb": dir_size_mb(ds.table_dir),
        "index_mb": index_mb,
        "peak_mem_mb": round(peak.peak_mb),
        **results.machine(),
    }
    results.append_rows("build.csv", results.BUILD_COLUMNS, [row])
    print(
        f"  ingest {row['ingest_s']}s, index {row['index_s']}s ({index_type}), "
        f"database {row['db_mb']} MB (indexes {row['index_mb']} MB), peak memory {row['peak_mem_mb']} MB -> build.csv"
    )


def reload_server() -> None:
    """Ask the server to reopen its tables."""
    try:
        urllib.request.urlopen(urllib.request.Request(f"{SERVER_URL}/reload", method="POST"), timeout=10)
        print("server reloaded")
    except OSError:
        print(f"no server answered on {SERVER_URL}, nothing to reload")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataset_arg(parser)
    parser.add_argument("--partitions", type=int, help="IVF partitions (default: see config.INDEX_PARAMS and index_defaults)")
    parser.add_argument("--sub-vectors", type=int, help="PQ sub-vectors (default: see config.INDEX_PARAMS and index_defaults)")
    parser.add_argument("--skip-recall-check", action="store_true", help="skip the recall check (used by `db load`, which is timed)")
    parser.add_argument("--no-reload", action="store_true", help="do not ask the running server to reopen its table (used by the server itself)")
    args = parser.parse_args()

    db = lancedb.connect(DB_URI)
    done, failed = [], []
    for ds in select_datasets(args.dataset):
        try:
            populate(db, ds, args.partitions, args.sub_vectors, recall_check=not args.skip_recall_check)
            done.append(ds.name)
        except (Exception, SystemExit) as exc:  # ingest/build stop with SystemExit on missing files or bad parameters
            print(f"{ds.name}: FAILED: {exc}")
            failed.append(ds.name)

    print(f"\npopulated: {', '.join(done) or 'none'}")
    if failed:
        print(f"failed: {', '.join(failed)}")
    if not args.no_reload:
        reload_server()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
