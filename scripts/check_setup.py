"""DB side: check that the whole setup works, per dataset, directly against the database in the db container:

  docker compose run --rm populate python scripts/check_setup.py        (dataset from $DATASET, or --dataset all)

Verifies, in order: the dataset files exist; the table matches the manifest (row count, dimension); the vector index
exists, covers all rows and uses the metric from config.DATASETS; exact search reproduces the ground truth (this
catches a wrong metric or id mapping; pass --all-queries to verify the whole test set); approximate search works;
and active goals 2-7, 10-11, 13-14, and 17 give sensible answers.
Exit code is 1 if anything FAILs.
"""
import argparse
import json
import sys

import lancedb
import numpy as np

from lancedb_bench.config import DB_URI, add_dataset_arg, select_datasets
from lancedb_bench.data import read_ground_truth, read_queries
from lancedb_bench.goals import (
    Context,
    goal_2,
    goal_3,
    goal_4,
    goal_5,
    goal_6,
    goal_7,
    goal_10,
    goal_11,
    goal_13,
    goal_14,
    goal_17,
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

    # Smoke-test active DB-side goals (2-7, 10-11, 13-14, 17)
    sample_ids = [0, min(1, ctx.rows - 1), min(2, ctx.rows - 1)]
    sample_ids = list(dict.fromkeys(sample_ids))

    lines_2 = goal_2(ctx, 0, 5)["lines"]
    ok &= report(*(("PASS", "goal 2 (id 0, k=5)", f"{len(lines_2)} neighbors, first: {lines_2[0]}") if len(lines_2) == 5 and not lines_2[0].startswith("0 ") else ("FAIL", "goal 2", f"got {lines_2}")))

    lines_3 = goal_3(ctx, sample_ids, 3)["lines"]
    ok &= report(*(("PASS", "goal 3 (set per-member)", f"{len(lines_3)} lines") if len(lines_3) == 3 * len(sample_ids) else ("FAIL", "goal 3", f"got {len(lines_3)} lines")))

    lines_4 = goal_4(ctx, sample_ids, 5)["lines"]
    ids_4 = [int(x.split()[0]) for x in lines_4]
    ok &= report(*(("PASS", "goal 4 (set top-k)", f"{len(lines_4)} unique neighbors") if len(lines_4) == 5 and len(set(ids_4)) == 5 and not (set(ids_4) & set(sample_ids)) else ("FAIL", "goal 4", f"got {lines_4}")))

    radius = float(lines_2[-1].split()[1]) if lines_2 else 0.5
    lines_5 = goal_5(ctx, 0, radius)["lines"]
    ok &= report(*(("PASS", "goal 5 (radius)", f"{len(lines_5)} results within {radius:.4f}") if all(float(x.split()[1]) <= radius + 1e-6 for x in lines_5) else ("FAIL", "goal 5", f"got {lines_5[:3]}")))

    count_6 = int(goal_6(ctx, sample_ids, radius)["lines"][0])
    ok &= report(*(("PASS", "goal 6 (union count)", f"{count_6} distinct neighbors") if count_6 >= 0 else ("FAIL", "goal 6", f"got {count_6}")))

    lines_7 = goal_7(ctx, 0, ctx.rows - 1, 5)["lines"]
    ids_7 = [int(x.split()[0]) for x in lines_7]
    ok &= report(*(("PASS", "goal 7 (midpoint)", f"{len(lines_7)} neighbors") if len(lines_7) == 5 and 0 not in ids_7 and (ctx.rows - 1) not in ids_7 else ("FAIL", "goal 7", f"got {lines_7}")))

    r_min = round(radius / 2, 6)
    lines_10 = goal_10(ctx, 0, r_min, radius)["lines"]
    ok &= report(*(("PASS", "goal 10 (donut)", f"{len(lines_10)} results in [{r_min}, {radius}]") if all(r_min - 1e-6 <= float(x.split()[1]) <= radius + 1e-6 for x in lines_10) else ("FAIL", "goal 10", f"got {lines_10[:3]}")))

    parts_11 = goal_11(ctx, sample_ids, radius)["lines"][0].split()
    ok &= report(*(("PASS", "goal 11 (batch analytics)", " ".join(parts_11)) if len(parts_11) == 5 else ("FAIL", "goal 11", f"got {parts_11}")))

    vec_13 = goal_13(ctx, 0)["lines"][0].split()
    ok &= report(*(("PASS", "goal 13 (select)", f"{len(vec_13)} floats") if len(vec_13) == ctx.dim else ("FAIL", "goal 13", f"got {len(vec_13)} values, expected {ctx.dim}")))

    upper_14 = min(999, ctx.rows - 1)
    count_14 = int(goal_14(ctx, 0, upper_14)["lines"][0])
    ok &= report(*(("PASS", "goal 14 (range count)", f"0..{upper_14} -> {count_14}") if count_14 == upper_14 + 1 else ("FAIL", "goal 14", f"got {count_14}, expected {upper_14 + 1}")))

    d_17 = float(goal_17(ctx, 0, ctx.rows - 1)["lines"][0])
    ok &= report(*(("PASS", "goal 17 (cosine distance)", f"{d_17:.6f}") if 0 <= d_17 <= 2 else ("FAIL", "goal 17", f"distance {d_17}")))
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
