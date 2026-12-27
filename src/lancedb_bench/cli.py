"""`db`: the one command line every team implements (client container, talks to the db container over HTTP).

    db load <dataset>                  create the table `vectors` and fill it with the dataset's train.csv (replaces any other)
    db exec <query> [params...]        run a query on the data currently in the database, print the output
    db clean                           empty the table and drop it from the database
    db test <dataset...|all> [--plan FILE] [--keep] [--skip-q1] [--queries 2,4,8,11] [--tag NAME]
                                       load -> every query of the test plan once (output not printed) -> clean, measured;
                                       prints a summary of the performance measures and the path of the results CSV

Datasets: cohere, nytimes, ccnews, glove (short names; the full folder names work too, also pubmed and uform).
Input vectors are files, one vector per line, comma-separated numbers; query output goes to stdout (one stored vector per
line, comma-separated float32 numbers, nearest first, unless the query says otherwise), notes and errors to stderr.
Exit code: 0 success, 2 invalid parameters, 1 any other failure. The server comes from $SERVER_URL.
"""
import argparse
import sys
from pathlib import Path

import httpx

from lancedb_bench.client import Client, InvalidParameters
from lancedb_bench.config import ALIASES, DATASETS, Dataset, get_dataset, resolve_dataset_name
from lancedb_bench.spec import USAGE

EXIT_OK, EXIT_FAILURE, EXIT_INVALID = 0, 1, 2
HELP = __doc__ + "\n" + USAGE.replace("Usage: db <goal> <params...>   (dataset from $DATASET, default glove-200-angular)", "Queries (`db exec <query> <params...>`):").replace("  db ", "  db exec ")


def dataset_arg(name: str) -> Dataset:
    if resolve_dataset_name(name) not in DATASETS:
        raise InvalidParameters(f"unknown dataset {name!r}; known: {', '.join(ALIASES)} (or {', '.join(DATASETS)})")
    return get_dataset(name)


def cmd_load(client: Client, argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="db load", description="Create the table and fill it with train.csv of a dataset.")
    p.add_argument("dataset")
    p.add_argument("--reset", action="store_true", help="reload even if this dataset is already loaded")
    a = p.parse_args(argv)
    ds = dataset_arg(a.dataset)
    out = client.load(ds.name, reset=a.reset)
    state = "already loaded" if out.get("skipped") else "loaded"
    disk = f", {out['disk_mb']} MB on disk" if out.get("disk_mb") is not None else ""
    print(f"{state}: {out['dataset']} ({out['rows']} vectors, dimension {out['dim']}{disk})", file=sys.stderr)
    return EXIT_OK


def cmd_exec(client: Client, argv: list[str]) -> int:
    if not argv or not argv[0].isdigit():
        print(HELP, file=sys.stderr)
        return EXIT_INVALID
    out = client.goal(int(argv[0]), argv[1:])
    if out["lines"]:
        print("\n".join(out["lines"]))
    if out.get("note"):
        print(out["note"], file=sys.stderr)
    return EXIT_FAILURE if out.get("failed") else EXIT_OK


def cmd_clean(client: Client, argv: list[str]) -> int:
    argparse.ArgumentParser(prog="db clean", description="Empty the table and drop it.").parse_args(argv)
    out = client.clean()
    disk = f" ({out['disk_mb']} MB before clean)" if out.get("disk_mb") is not None else ""
    print(f"dropped table {out['dropped']}{disk}" if out["dropped"] else "the database was already empty", file=sys.stderr)
    return EXIT_OK


def cmd_test(client: Client, argv: list[str]) -> int:
    from lancedb_bench.config import BASELINE_DATASETS
    from lancedb_bench.runner import parse_query_filter, print_summary, run_test
    p = argparse.ArgumentParser(prog="db test", description="load -> queries of the test plan -> clean, measured.")
    p.add_argument("datasets", nargs="+", help="`all` (4 baseline datasets) or dataset names")
    p.add_argument("--plan", help="test plan file (default: <dataset folder>/test_plan.txt)")
    p.add_argument("--keep", action="store_true", help="skip the final clean (the dataset stays loaded)")
    p.add_argument("--skip-q1", action="store_true", help="skip query 1 (ground-truth check) when re-timing large datasets")
    p.add_argument("--queries", help="comma-separated query numbers to run from the plan (e.g. 2,4,8,11)")
    p.add_argument("--tag", help="profile label for CSV filename and column (default: auto-detected from db cgroup limits)")
    a = p.parse_args(argv)
    datasets = [Dataset(n) for n in BASELINE_DATASETS] if [d.lower() for d in a.datasets] == ["all"] else [dataset_arg(d) for d in a.datasets]
    if a.plan and len(datasets) > 1:
        raise InvalidParameters("--plan works with one dataset only")
    queries = parse_query_filter(a.queries) if a.queries else None
    failed = False
    for ds in datasets:
        path, rows = run_test(
            client,
            ds,
            Path(a.plan) if a.plan else None,
            keep=a.keep and ds is datasets[-1],
            skip_q1=a.skip_q1,
            queries=queries,
            tag=a.tag,
            log=lambda m: print(m, file=sys.stderr),
        )
        print_summary(ds, rows, path)
        failed |= any(r["status"] != "ok" for r in rows)
    return EXIT_FAILURE if failed else EXIT_OK


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args or args[0] in ("-h", "--help", "help"):
        print(HELP)
        return EXIT_OK
    handlers = {"load": cmd_load, "exec": cmd_exec, "clean": cmd_clean, "test": cmd_test}
    if args[0] not in handlers:
        print(f"unknown command {args[0]!r}; commands: {', '.join(handlers)} (`db help`)", file=sys.stderr)
        return EXIT_INVALID
    try:
        return handlers[args[0]](Client(), args[1:])
    except (InvalidParameters, ValueError) as exc:
        print(f"invalid parameters: {exc}", file=sys.stderr)
        return EXIT_INVALID
    except (RuntimeError, httpx.HTTPError) as exc:
        print(f"failed: {exc}", file=sys.stderr)
        return EXIT_FAILURE


if __name__ == "__main__":
    sys.exit(main())
