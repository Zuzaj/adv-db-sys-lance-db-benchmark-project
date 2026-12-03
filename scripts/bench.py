"""Client side: run the benchmark goal (db 1) for k = 10 and 100 on one or all baseline datasets (`docker compose run --rm benchmark`).

Reads test.csv and ground_truth.csv from DATA_DIR (/data, read-only), sends each query individually over HTTP to
POST /search, records both client end-to-end latency and DB-internal latency, and appends rows to RESULTS_DIR/search.csv.
Dataset: $DATASET (default glove-200-angular), or `--dataset NAME`, or `all` (5 baseline datasets).
"""
import argparse
import sys

from lancedb_bench.client import Client, InvalidParameters
from lancedb_bench.config import add_dataset_arg, select_datasets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataset_arg(parser)
    parser.add_argument("--n-queries", type=int, default=1000, help="first N test queries (default 1000)")
    parser.add_argument("-k", type=int, nargs="+", default=[10, 100])
    args = parser.parse_args()

    client = Client()
    client.reload()
    failed = False
    for ds in select_datasets(args.dataset):
        for k in args.k:
            print(f"\n{ds.name}, k={k}")
            try:
                out = client.goal(1, ds.name, [args.n_queries, k])
            except InvalidParameters as exc:
                print(f"  skipped: {exc}")
                continue
            except RuntimeError as exc:
                print(f"  FAILED: {exc}")
                failed = True
                continue
            print("\n".join(f"  {line}" for line in out["lines"]))
            print(f"  ({out['note']})")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
