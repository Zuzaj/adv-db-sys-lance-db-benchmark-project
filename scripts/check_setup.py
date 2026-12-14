"""DB side: check that the whole setup works, per dataset, directly against the database in the db container:

  docker compose run --rm populate python scripts/check_setup.py        (dataset from $DATASET, or --dataset all)

Verifies, in order: the dataset files exist; the table matches the manifest (row count, dimension); the vector index
exists, covers all rows and uses the metric from config.DATASETS; exact search reproduces the ground truth (this
catches a wrong metric or id mapping; pass --all-queries to verify the whole test set); approximate search works;
and active goals 2-12 give sensible answers (using the first test vectors as inputs).
Exit code is 1 if anything FAILs.
"""
import argparse
import json
import sys

import lancedb
import numpy as np

from lancedb_bench.config import DB_URI, add_dataset_arg, loaded_dataset, select_datasets
from lancedb_bench.data import read_ground_truth, read_queries
from lancedb_bench.goals import (
    Context,
    fmt_vector,
    goal_2,
    goal_3,
    goal_4,
    goal_5,
    goal_6,
    goal_7,
    goal_8,
    goal_9,
    goal_10,
    goal_11,
    goal_12,
    search,
)

EXACT_RECALL_MIN = 0.98  # float32 ties and rounding can cost a little against the float64 ground truth


def check(db, ds, n_queries: int | None) -> bool:
    ok = True

    def report(status: str, label: str, detail: str = "") -> bool:
        print(f"  [{status:4}] {label}" + (f": {detail}" if detail else ""))
        return status != "FAIL"

    missing = [p.name for p in (ds.train_path, ds.test_path, ds.truth_path, ds.manifest_path) if not p.exists()]
    if missing:
        return report("FAIL", "dataset files", f"missing in {ds.dir}: {', '.join(missing)} (scripts/download.py --dataset {ds.name})")
    report("PASS", "dataset files", "train.csv, test.csv, ground_truth.csv, manifest.json present")
    manifest = json.loads(ds.manifest_path.read_text())

    if ds.table not in list(db.list_tables().tables):
        return report("FAIL", "table", "not in the database: run `docker compose run --rm populate`")
    if loaded_dataset() != ds.name:
        return report("FAIL", "table", f"the table holds {loaded_dataset() or 'no dataset'}, not {ds.name}: run `db load {ds.name}` or populate it first")
    ctx = Context.open(db, ds)
    ok &= report(*(("PASS", "rows", str(ctx.rows)) if ctx.rows == manifest["train_rows"] else ("FAIL", "rows", f"table has {ctx.rows}, manifest says {manifest['train_rows']}")))
    ok &= report(*(("PASS", "dimension", str(ctx.dim)) if ctx.dim == manifest["dimension"] else ("FAIL", "dimension", f"table has {ctx.dim}, manifest says {manifest['dimension']}")))

    indexes = ctx.table.list_indices()
    vector_index = next((i for i in indexes if list(i.columns) == ["vector"]), None)
    if vector_index is None:
        report("WARN", "vector index", "none: searches are brute force; run populate")
    else:
        metric = ((vector_index.index_details or {}).get("metric_type") or "").lower()
        detail = f"{vector_index.index_type}, {vector_index.size_bytes / 1048576:.1f} MB, metric {metric}"
        if vector_index.num_unindexed_rows:
            report("WARN", "vector index", f"{detail}; {vector_index.num_unindexed_rows} rows not indexed yet")
        elif metric != ds.metric:
            ok &= report("FAIL", "vector index metric", f"{detail}, but config.DATASETS says {ds.metric}")
        else:
            report("PASS", "vector index", detail)

    n = manifest["queries"] if n_queries is None else min(n_queries, manifest["queries"])
    queries = read_queries(ds.test_path, n)[1]
    truth, truth_dists = read_ground_truth(ds.truth_path, n)
    k = min(10, ctx.max_k)
    recalls, diffs = [], []
    for q in range(n):
        res = search(ctx, queries[q], k, exact=True)
        recalls.append(len(set(res["id"].to_pylist()) & set(truth[q, :k].tolist())) / k)
        have = ~np.isnan(truth_dists[q, :k])
        if have.any():
            diffs.append(np.abs(np.array(res["_distance"].to_pylist())[have] - truth_dists[q, :k][have]).max())
    if np.mean(recalls) >= EXACT_RECALL_MIN:
        report("PASS", f"exact search vs ground truth ({n} queries)", f"recall@{k} = {np.mean(recalls):.4f}")
    else:
        ok &= report("FAIL", f"exact search vs ground truth ({n} queries)",
                     f"recall@{k} = {np.mean(recalls):.4f}: wrong metric ({ds.metric}) or ids not matching row positions?")
    report("INFO", "distance values", f"max |db - ground truth| = {max(diffs):.2e}" if diffs else "ground truth has no distances")

    approx = [len(set(search(ctx, queries[q], k)["id"].to_pylist()) & set(truth[q, :k].tolist())) / k for q in range(n)]
    ok &= report("PASS" if np.mean(approx) > 0 or vector_index is None else "FAIL", "approximate search", f"recall@{k} = {np.mean(approx):.4f}")

    # Smoke-test the DB-side goals 2-12 with test vectors as inputs
    q1, q5 = queries[:1].astype(np.float64), queries[:min(5, n)].astype(np.float64)
    pair = queries[:2].astype(np.float64) if n >= 2 else None

    def parse(line: str) -> np.ndarray:
        return np.array([float(x) for x in line.split(",")], dtype=np.float32)

    lines_2 = goal_2(ctx, q1, 5)["lines"]
    ok &= report(*(("PASS", "goal 2 (kNN, k=5)", f"{len(lines_2)} vectors") if len(lines_2) == min(5, ctx.rows) and all(len(parse(x)) == ctx.dim for x in lines_2) else ("FAIL", "goal 2", f"got {len(lines_2)} lines")))

    lines_3 = goal_3(ctx, q5, [3])["lines"]
    ok &= report(*(("PASS", "goal 3 (kNN per vector)", f"{len(lines_3)} lines") if len(lines_3) == 3 * len(q5) else ("FAIL", "goal 3", f"got {len(lines_3)} lines")))

    lines_4 = goal_4(ctx, q5, 5)["lines"]
    ok &= report(*(("PASS", "goal 4 (kNN of a set in total)", f"{len(lines_4)} unique vectors") if len(lines_4) == 5 and len(set(lines_4)) == 5 else ("FAIL", "goal 4", f"got {len(lines_4)} lines, {len(set(lines_4))} unique")))

    # radius = distance of the 10th exact neighbor of query 0 (a sphere then holds about 10 vectors)
    radius = float(search(ctx, queries[0], 10, exact=True)["_distance"].to_pylist()[-1])
    lines_5 = goal_5(ctx, q1, radius)["lines"]
    ok &= report(*(("PASS", "goal 5 (sphere)", f"{len(lines_5)} vectors within {radius:.4f}") if len(lines_5) >= 10 else ("FAIL", "goal 5", f"got {len(lines_5)} < 10 vectors")))

    lines_6 = goal_6(ctx, q5, radius)["lines"]
    counts_6 = [int(c) for c in lines_6[0].split(",")]
    ok &= report(*(("PASS", "goal 6 (sphere per vector)", f"counts {counts_6}") if len(counts_6) == len(q5) and len(lines_6) == 1 + sum(counts_6) and counts_6[0] == len(lines_5) else ("FAIL", "goal 6", f"counts {counts_6}, {len(lines_6)} lines")))

    r_min = round(radius / 2, 6)
    lines_7 = goal_7(ctx, q1, r_min, radius)["lines"]
    ok &= report(*(("PASS", "goal 7 (donut)", f"{len(lines_7)} vectors in [{r_min}, {radius:.4f}]") if len(lines_7) <= len(lines_5) else ("FAIL", "goal 7", f"{len(lines_7)} > sphere {len(lines_5)}")))

    stats_8 = goal_8(ctx, q5, radius)["lines"]
    ok &= report(*(("PASS", "goal 8 (sphere statistics)", stats_8[0]) if len(stats_8) == len(q5) and all(len(x.split(",")) == 4 for x in stats_8) else ("FAIL", "goal 8", f"got {stats_8}")))

    if pair is not None:
        lines_9 = goal_9(ctx, pair)["lines"]
        ok &= report(*(("PASS", "goal 9 (midpoint NN)", "1 vector") if len(lines_9) == 1 and len(parse(lines_9[0])) == ctx.dim else ("FAIL", "goal 9", f"got {len(lines_9)} lines")))

    top = min(99, ctx.rows - 1)
    lines_10 = goal_10(ctx, 0, top)["lines"]
    ok &= report(*(("PASS", "goal 10 (id range)", f"ids 0..{top} -> {len(lines_10)} vectors") if len(lines_10) == top + 1 else ("FAIL", "goal 10", f"got {len(lines_10)}, expected {top + 1}")))

    lines_11 = goal_11(ctx, 10, q1, min(50, ctx.rows))["lines"]
    ok &= report(*(("PASS", "goal 11 (reverse kNN, k=10, m=50)", f"{len(lines_11)} vectors") if len(lines_11) <= min(50, ctx.rows) else ("FAIL", "goal 11", f"got {len(lines_11)}")))

    lines_12 = goal_12(ctx, q5, 10)["lines"]
    ok &= report(*(("PASS", "goal 12 (outlier)", "1 of the input vectors") if len(lines_12) == 1 and lines_12[0] in {fmt_vector(v) for v in q5} else ("FAIL", "goal 12", f"got {lines_12}")))
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataset_arg(parser)
    parser.add_argument("--n-queries", type=int, default=50, help="test queries used for the recall checks")
    parser.add_argument("--all-queries", action="store_true", help="check exact search on every test query in the dataset")
    args = parser.parse_args()

    db = lancedb.connect(DB_URI)
    outcome = {}
    for ds in select_datasets(args.dataset):
        print(f"\n{ds.name} (metric {ds.metric})")
        try:
            outcome[ds.name] = check(db, ds, None if args.all_queries else args.n_queries)
        except Exception as exc:  # keep going so one broken dataset does not hide the others
            print(f"  [FAIL] unexpected error: {type(exc).__name__}: {exc}")
            outcome[ds.name] = False
    print("\nsummary")
    for name, ok in outcome.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    sys.exit(0 if all(outcome.values()) else 1)


if __name__ == "__main__":
    main()
