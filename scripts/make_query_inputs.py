"""Create the shared query input files and the common CLI commands for the four class datasets.

Everything is derived from the dataset files, so every team gets the same inputs:
  - vector.csv  test.csv row 0                (1 vector)
  - set.csv     test.csv rows 1..5            (5 vectors)
  - pair.csv    test.csv rows 6..7            (2 vectors)
(the file names of the shared inputs on the benchmark server, ~/ADB/<dataset>/inputs/. The server's files are the official
ones: use them, with ~/ADB/<dataset>/test_plan.txt, for comparable results. These generated ones are for local runs.)
Vectors are copied as text (no rounding), one vector per line, comma-separated, no brackets.
Distances come from ground_truth.csv (exact cosine distances of the 100 nearest train vectors of each test query);
each radius is the midpoint between two consecutive neighbor distances, so the expected counts are unambiguous.

Usage: uv run python scripts/make_query_inputs.py
Output: queries/<dataset>/{vector,set,pair}.csv, commands.md, test_plan.txt (for `db test <dataset> --plan queries/<dataset>/test_plan.txt`)
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "queries"
DATASETS = ["glove-200-angular", "ccnews-nomic-768-normalized", "nytimes-256-angular", "cohere-small-100k"]
MIN_GAP = 1e-5  # distance gap needed around a radius so rounding to 6 decimals cannot change a count

ONE, FIVE, TWO = [0], [1, 2, 3, 4, 5], [6, 7]
K_KNN, K_TOTAL, K_OUTLIER, K_REVERSE, M_REVERSE = 10, 20, 10, 100, 200  # reverse kNN: k, and m candidates (group 02 test plan)
RANKS = {"sphere": 50, "donut_min": 20, "donut_max": 60, "set": 30}  # neighbors inside the radius
ID_FROM, ID_TO = 100, 109


def read_test_vectors(path: Path, wanted: set[int]) -> dict[int, str]:
    out = {}
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if int(row[0]) in wanted:
                out[int(row[0])] = row[1].strip().strip("[]").replace(" ", "")
            if len(out) == len(wanted):
                break
    return out


def read_gt_distances(path: Path, wanted: set[int]) -> dict[int, list[float]]:
    out = {q: [] for q in wanted}
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for qid, rank, _nid, dist in reader:
            if int(qid) in wanted:
                out[int(qid)].append(float(dist))  # rows are ordered by rank
    return out


def radius_after(dists: list[float], n: int) -> float:
    """Radius that contains about the n nearest neighbors: the midpoint of the first gap after rank n that is wide enough."""
    for i in range(n, len(dists) - 1):
        lo, hi = dists[i - 1], dists[i]
        if hi - lo >= 2 * MIN_GAP:
            return round((lo + hi) / 2, 6)
    raise ValueError(f"no usable gap after rank {n}")


def write_vectors(path: Path, ids: list[int], vecs: dict[int, str]) -> None:
    path.write_text("\n".join(vecs[i] for i in ids) + "\n")


def build(name: str) -> dict:
    d = DATA / name
    vecs = read_test_vectors(d / "test.csv", set(ONE + FIVE + TWO))
    gt = read_gt_distances(d / "ground_truth.csv", set(ONE + FIVE + TWO))
    dim = len(vecs[0].split(","))
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    write_vectors(out / "vector.csv", ONE, vecs)
    write_vectors(out / "set.csv", FIVE, vecs)
    write_vectors(out / "pair.csv", TWO, vecs)

    r_sphere = radius_after(gt[0], RANKS["sphere"])
    r_min, r_max = radius_after(gt[0], RANKS["donut_min"]), radius_after(gt[0], RANKS["donut_max"])
    r_set = min(radius_after(gt[q], RANKS["set"]) for q in FIVE)  # smallest of the 5: stays below every 100th distance
    # expected counts straight from the ground truth (valid because every radius is below the 100th distance)
    assert max(r_sphere, r_max) < gt[0][-1] and all(r_set < gt[q][-1] for q in FIVE)
    counts_set = [sum(x <= r_set for x in gt[q]) for q in FIVE]
    margin = min(min(abs(x - r_set) for x in gt[q]) for q in FIVE)
    assert margin > 1e-6, f"{name}: a neighbor distance is within {margin} of the set radius {r_set}"
    expected = {
        "q5_sphere_count": sum(x <= r_sphere for x in gt[0]),
        "q6_counts_per_vector": counts_set,
        "q6_min_gap_to_radius": margin,
        "q7_donut_count": sum(r_min <= x <= r_max for x in gt[0]),
    }
    p = f"queries/{name}"
    commands = {
        1: f"db exec 1 data/{name}/test.csv data/{name}/ground_truth.csv",
        2: f"db exec 2 {p}/vector.csv {K_KNN}",
        3: f"db exec 3 {p}/set.csv {K_KNN}",
        4: f"db exec 4 {p}/set.csv {K_TOTAL}",
        5: f"db exec 5 {p}/vector.csv {r_sphere}",
        6: f"db exec 6 {p}/set.csv {r_set}",
        7: f"db exec 7 {p}/vector.csv {r_min} {r_max}",
        8: f"db exec 8 {p}/set.csv {r_set}",
        9: f"db exec 9 {p}/pair.csv",
        10: f"db exec 10 {ID_FROM} {ID_TO}",
        11: f"db exec 11 {K_REVERSE} {p}/vector.csv {M_REVERSE}",
        12: f"db exec 12 {p}/set.csv {K_OUTLIER}",
    }
    lines = [f"# {name} (dimension {dim})", "", "```bash"]
    lines += [commands[n] for n in sorted(commands)]
    lines += ["```", "", "Expected results that follow from `ground_truth.csv` (cosine distance, inclusive):", "",
              f"- query 5: {expected['q5_sphere_count']} vectors",
              f"- query 6: counts {expected['q6_counts_per_vector']} (smallest gap between the radius and a neighbor distance: {margin:.2e})",
              f"- query 7: {expected['q7_donut_count']} vectors", ""]
    (out / "commands.md").write_text("\n".join(lines))
    plan = [f"# test plan for {name} (paths relative to this folder or to data/{name}/); run: db test {name} --plan queries/{name}/test_plan.txt"]
    plan += [re.sub(r"^db exec (\d+) ", r"\1 ", c).replace(f"data/{name}/", "").replace(f"{p}/", "") for _, c in sorted(commands.items())]
    (out / "test_plan.txt").write_text("\n".join(plan) + "\n")
    (out / "expected.json").write_text(json.dumps({"radii": {"sphere": r_sphere, "donut": [r_min, r_max], "set": r_set}, **expected}, indent=2) + "\n")
    return {"name": name, "dim": dim, "commands": commands, "expected": expected}


def main() -> int:
    OUT.mkdir(exist_ok=True)
    results = [build(n) for n in DATASETS]
    for r in results:
        print(r["name"], r["dim"], r["expected"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
