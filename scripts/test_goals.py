"""Self-contained E2E test of the `db` CLI (load, exec 1-12, clean, test), the load script and check_setup.

Creates a tiny synthetic dataset (512 float32 vectors x 16 dims, 20 test queries, exact cosine ground truth) in an
isolated temporary directory so ./data, ./db, and ./results are never touched. Runs:
  1. scripts/load.py (DDL schema -> 50k-batch ingest -> compaction, no index)
  2. scripts/check_setup.py --all-queries
  3. Live uvicorn server + `python -m lancedb_bench.cli` for queries 1-12 (vector files as input, checked against NumPy) and exit-code-2 error cases
  4. db clean, db load, db exec on an empty database, db test (results CSV)

Usage:
  uv run python scripts/test_goals.py
"""
import csv
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

DATASET = "cohere-small-100k"  # uses a registered baseline name inside the isolated temp DATA_DIR
N_TRAIN = 512
N_TEST = 20
DIM = 16
K_TRUTH = 100
REPO_ROOT = Path(__file__).resolve().parent.parent


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def write_synthetic_dataset(data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    ds_dir = data_dir / DATASET
    ds_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    train = rng.standard_normal((N_TRAIN, DIM)).astype(np.float32)
    test = rng.standard_normal((N_TEST, DIM)).astype(np.float32)

    def write_vecs(path: Path, arr: np.ndarray) -> None:
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "vector"])
            for idx, row in enumerate(arr):
                w.writerow([idx, "[" + ",".join(f"{float(x):.7g}" for x in row) + "]"])

    write_vecs(ds_dir / "train.csv", train)
    write_vecs(ds_dir / "test.csv", test)

    # Exact cosine ground truth
    train_u = train / np.linalg.norm(train, axis=1, keepdims=True)
    test_u = test / np.linalg.norm(test, axis=1, keepdims=True)
    dists = 1.0 - test_u @ train_u.T  # (N_TEST, N_TRAIN)
    order = np.argsort(dists, axis=1)[:, :K_TRUTH]
    with open(ds_dir / "ground_truth.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["query_id", "rank", "neighbor_id", "distance"])
        for q in range(N_TEST):
            for r in range(K_TRUTH):
                nbr = int(order[q, r])
                w.writerow([q, r, nbr, f"{float(dists[q, nbr]):.8f}"])

    manifest = {
        "train_rows": N_TRAIN,
        "queries": N_TEST,
        "dimension": DIM,
        "neighbors_per_query": K_TRUTH,
    }
    (ds_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return train, test


def run_cmd(args: list[str], env: dict[str, str], expect_code: int = 0) -> subprocess.CompletedProcess:
    proc = subprocess.run(args, cwd=REPO_ROOT, env=env, capture_output=True, text=True)
    if proc.returncode != expect_code:
        raise AssertionError(
            f"command {args} exited with {proc.returncode} (expected {expect_code})\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc


def wait_for_health(url: str, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=2) as resp:
                if resp.status == 200:
                    return
        except OSError:
            time.sleep(0.25)
    raise RuntimeError(f"server did not become healthy at {url} within {timeout_s}s")


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="lancedb_e2e_") as tmp:
        root = Path(tmp)
        data_dir, db_dir, results_dir = root / "data", root / "db", root / "results"
        train, test = write_synthetic_dataset(data_dir)

        port = free_port()
        server_url = f"http://127.0.0.1:{port}"
        env = {
            **os.environ,
            "DATA_DIR": str(data_dir),
            "DB_URI": str(db_dir),
            "RESULTS_DIR": str(results_dir),
            "DATASET": DATASET,
            "SERVER_URL": server_url,
        }

        print("[1/5] Testing scripts/load.py (DDL schema + ingest + compaction, no index)...")
        run_cmd([sys.executable, "scripts/load.py", "--dataset", DATASET], env)
        assert (db_dir / "vectors.lance").exists() and (db_dir / "loaded_dataset.txt").read_text() == DATASET
        print("  PASS: scripts/load.py")

        print("[2/5] Testing check_setup.py --all-queries...")
        run_cmd([sys.executable, "scripts/check_setup.py", "--dataset", DATASET, "--all-queries"], env)
        print("  PASS: check_setup.py --all-queries")

        print(f"[3/5] Starting uvicorn on {server_url} and testing all active CLI goals...")
        server_log = root / "server.log"
        log_fh = open(server_log, "w", encoding="utf-8")
        server_proc = subprocess.Popen(
            [
                sys.executable, "-m", "uvicorn", "lancedb_bench.server:app",
                "--host", "127.0.0.1", "--port", str(port), "--workers", "1", "--no-access-log",
            ],
            cwd=REPO_ROOT,
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
        )
        try:
            wait_for_health(server_url)
            cli = [sys.executable, "-m", "lancedb_bench.cli"]

            # Inputs: test vectors as comma-separated text files (the shared query-input format)
            def write_inputs(name: str, rows: np.ndarray) -> str:
                path = root / name
                path.write_text("\n".join(",".join(f"{float(x):.7g}" for x in r) for r in rows) + "\n")
                return str(path)

            f1, f5, f2 = write_inputs("vector_1.csv", test[:1]), write_inputs("vectors_5.csv", test[1:6]), write_inputs("vectors_2.csv", test[6:8])
            train_u = train / np.linalg.norm(train, axis=1, keepdims=True)

            def exact(vecs: np.ndarray) -> np.ndarray:  # cosine distances (len(vecs), N_TRAIN), float64 brute force
                u = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
                return 1.0 - u @ train_u.T

            def out_vectors(args: list[str]) -> np.ndarray:
                lines = run_cmd(cli + ["exec"] + args, env).stdout.strip().splitlines()
                return np.array([[float(x) for x in line.split(",")] for line in lines]).reshape(len(lines), DIM)

            def as_ids(vecs: np.ndarray) -> list[int]:  # map output vectors back to train ids (they are stored float32)
                return [int(np.argmin(np.abs(train - v).max(axis=1))) for v in vecs]

            def radius_after(dists: np.ndarray, n: int) -> float:  # midpoint of the gap after the n-th neighbor
                sd = np.sort(dists)
                return float((sd[n - 1] + sd[n]) / 2)

            # Goal 1: ground truth check
            out1 = run_cmd(cli + ["exec", "1", str(data_dir / DATASET / "test.csv"), str(data_dir / DATASET / "ground_truth.csv")], env)
            assert out1.stdout.startswith("passed (20/20 queries match exactly"), out1.stdout  # exact search
            print(f"  PASS: Goal 1 ({out1.stdout.strip()})")

            # Goal 2: kNN of one vector
            d0 = exact(test[:1])[0]
            got2 = as_ids(out_vectors(["2", f1, "5"]))
            assert got2 == np.argsort(d0, kind="stable")[:5].tolist(), got2  # exact search
            print("  PASS: Goal 2")

            # Goal 3: kNN per vector, with one k and with a list of k
            assert len(out_vectors(["3", f5, "4"])) == 20
            got3 = out_vectors(["3", f5, "1,2,3,4,5"])
            assert len(got3) == 15
            print("  PASS: Goal 3")

            # Goal 4: k in total for the set (distance to the nearest member)
            d5 = exact(test[1:6])
            got4 = as_ids(out_vectors(["4", f5, "5"]))
            expected4 = np.argsort(d5.min(axis=0))[:5].tolist()
            assert got4 == expected4, (got4, expected4)
            print("  PASS: Goal 4")

            # Goal 5: sphere (exact flat scan)
            radius = radius_after(d0, 20)
            got5 = as_ids(out_vectors(["5", f1, f"{radius:.7f}"]))
            assert got5 == np.argsort(d0, kind="stable")[:20].tolist(), got5
            print("  PASS: Goal 5")

            # Goal 6: counts line, then the vectors of each sphere
            lines6 = run_cmd(cli + ["exec", "6", f5, f"{radius:.7f}"], env).stdout.strip().splitlines()
            counts6 = [int(c) for c in lines6[0].split(",")]
            assert counts6 == [int((d5[i] <= radius).sum()) for i in range(5)] and len(lines6) == 1 + sum(counts6)
            print(f"  PASS: Goal 6 (counts {counts6})")

            # Goal 7: donut = sphere minus inner sphere; r_min = 0 gives Goal 5
            r_in = radius_after(d0, 8)
            got7 = as_ids(out_vectors(["7", f1, f"{r_in:.7f}", f"{radius:.7f}"]))
            assert got7 == np.argsort(d0, kind="stable")[8:20].tolist(), got7
            assert as_ids(out_vectors(["7", f1, "0", f"{radius:.7f}"])) == got5
            print("  PASS: Goal 7")

            # Goal 8: mean,median,stdev,variance of the distances within the sphere
            lines8 = run_cmd(cli + ["exec", "8", f1, f"{radius:.7f}"], env).stdout.strip().splitlines()
            sphere_d = np.sort(d0)[:20]
            mean8, med8, std8, var8 = (float(x) for x in lines8[0].split(","))
            assert abs(mean8 - sphere_d.mean()) < 1e-5 and abs(med8 - np.median(sphere_d)) < 1e-5
            assert abs(std8 - sphere_d.std()) < 1e-5 and abs(var8 - sphere_d.var()) < 1e-5
            assert run_cmd(cli + ["exec", "8", f1, "0"], env).stdout.strip() == ",,,"  # empty sphere
            print("  PASS: Goal 8")

            # Goal 9: nearest neighbor of the midpoint A/|A| + B/|B|
            a, b = test[6].astype(np.float64), test[7].astype(np.float64)
            mid = a / np.linalg.norm(a) + b / np.linalg.norm(b)
            got9 = as_ids(out_vectors(["9", f2]))
            assert got9 == [int(np.argmin(exact(mid[None, :])[0]))], got9
            print("  PASS: Goal 9")

            # Goal 10: vectors by id range (inclusive, ascending id)
            got10 = out_vectors(["10", "10", "14"])
            assert np.allclose(got10, train[10:15], atol=1e-5)
            print("  PASS: Goal 10")

            # Goal 11: reverse kNN: result vectors are among the m nearest of V and have V in their k nearest (exact)
            k11, m11 = 10, 60
            got11 = as_ids(out_vectors(["11", str(k11), f1, str(m11)]))
            cand = set(np.argsort(d0)[:m11].tolist())
            assert set(got11) <= cand
            dtrain = 1.0 - train_u @ train_u.T
            for x in got11:  # fewer than k other vectors strictly closer to x than V is (small tolerance for PQ/float32)
                closer = int((np.delete(dtrain[x], x) < d0[x] - 1e-5).sum())
                assert closer < k11, (x, closer)
            print(f"  PASS: Goal 11 ({len(got11)} reverse neighbors)")

            # Goal 12: the input vector with the largest distance to its k-th neighbor
            k12 = 10
            kth = np.sort(exact(test[1:6]), axis=1)[:, k12 - 1]
            got12 = out_vectors(["12", f5, str(k12)])
            assert len(got12) == 1 and np.allclose(got12[0], test[1 + int(np.argmax(kth))], atol=1e-5)
            print("  PASS: Goal 12")

            print("[4/5] Testing error handling (exit code 2)...")
            empty = root / "empty.csv"
            empty.write_text("")
            bad_dim = write_inputs("bad_dim.csv", test[:1, :DIM - 1])
            zero = write_inputs("zero.csv", np.zeros((1, DIM)))
            bad_cases = [
                ["13", "0"],                      # removed goal
                ["14", "0", "9"],                 # removed goal
                ["17", "0", "10"],                # removed goal
                ["2", str(root / "missing.csv"), "5"],  # file not found
                ["2", str(empty), "5"],           # no vectors
                ["2", f5, "5"],                   # 5 vectors where 1 is expected
                ["2", bad_dim, "5"],              # wrong dimension
                ["2", zero, "5"],                 # zero vector (cosine undefined)
                ["2", f1, "0"],                   # k < 1
                ["2", f1, str(N_TRAIN + 1)],      # k > rows
                ["3", f5, "1,2,3"],               # k_list length differs from the vector count
                ["7", f1, "0.5", "0.2"],          # r_min > r_max
                ["5", f1, "-0.1"],                # negative distance
                ["9", f5],                        # midpoint needs exactly 2 vectors
                ["10", "20", "10"],               # begin > end
                ["1", f1],                        # wrong number of parameters
            ]
            for case in bad_cases:
                run_cmd(cli + ["exec"] + case, env, expect_code=2)
            print(f"  PASS: all {len(bad_cases)} invalid/unavailable cases returned exit code 2")

            print("[5/5] Testing db clean / db load / db exec on an empty database / db test...")
            run_cmd(cli + ["clean"], env)
            assert not list(db_dir.glob("*.lance")), "table not dropped"
            run_cmd(cli + ["exec", "2", f1, "5"], env, expect_code=1)  # nothing loaded
            run_cmd(cli + ["load", "nosuchdataset"], env, expect_code=2)
            run_cmd(cli + ["load", "cohere"], env)  # short name; train.csv of the synthetic dataset
            assert len(out_vectors(["2", f1, "5"])) == 5
            assert (db_dir / "vectors.lance").exists() and not (db_dir / f"{DATASET.replace('-', '_')}.lance").exists(), "one table name for all datasets"
            (data_dir / DATASET / "test_plan.txt").write_text(
                "# test plan\n1  test.csv ground_truth.csv\n2  inputs/vector.csv 5\n3  inputs/set.csv 5   # set\n"
                "4  inputs/set.csv 5\n5  inputs/vector.csv 0.5\n8  inputs/set.csv 0.5\n"
                "9  inputs/pair.csv\n10 10 14\n11 10 inputs/vector.csv 30\n12 inputs/set.csv 3\n"
            )
            inputs = data_dir / DATASET / "inputs"
            inputs.mkdir()
            for name, rows in (("vector.csv", test[:1]), ("set.csv", test[1:6]), ("pair.csv", test[6:8])):
                (inputs / name).write_text("\n".join(",".join(f"{float(x):.7g}" for x in r) for r in rows) + "\n")
            out_t = run_cmd(cli + ["test", "cohere"], env)
            csv_paths = sorted(results_dir.glob(f"test_{DATASET}_unrestricted_*.csv"))
            assert len(csv_paths) == 1 and str(csv_paths[0]) in out_t.stdout, out_t.stdout
            with open(csv_paths[0], newline="") as fh:
                trows = list(csv.DictReader(fh))
            assert [r["step"] for r in trows] == ["load"] + ["exec"] * 10 + ["clean"], [r["step"] for r in trows]
            assert all(r["status"] == "ok" and r["profile"] == "unrestricted" for r in trows), trows
            assert all(float(r["time_ms"]) > 0 and float(r["cpu_ms"]) >= 0 for r in trows)
            assert all("ram_peak_mb" not in r for r in trows), "RAM measurement should be disabled by default"
            assert float(trows[0]["disk_mb"]) > 0 and float(trows[-1]["disk_mb"]) > 0, "disk_mb should be recorded on load and right before clean"
            assert all(r["disk_mb"] == "" for r in trows[1:-1]), "disk_mb should be empty on exec rows"
            q1_row = next(r for r in trows if r["step"] == "exec" and r["query"] == "1")
            assert round(float(q1_row["throughput"]) * float(q1_row["time_ms"]) / 1000) == N_TEST, q1_row
            assert all(r["throughput"] == "" for r in trows if r["step"] == "exec" and r["query"] != "1"), "throughput should be empty for single queries Q2-Q12"
            assert trows[-1]["throughput"] == "", "throughput should be empty for clean"
            assert round(float(trows[0]["throughput"]) * float(trows[0]["time_ms"]) / 1000) == N_TRAIN
            res = {r["query"]: r["result"] for r in trows if r["step"] == "exec"}
            assert res["2"] == "5 vectors" and res["1"].startswith("passed") and res["3"] == "25 vectors" and res["9"] == "1 vector", res  # result column: what came back
            assert all(res[q] for q in res), res
            assert not list(db_dir.glob("*.lance")), "db test did not clean"
            run_cmd(cli + ["test", "cohere", "--skip-q1"], env)
            csv_paths2 = sorted(results_dir.glob(f"test_{DATASET}_unrestricted_*.csv"))
            with open(csv_paths2[-1], newline="") as fh:
                srows = list(csv.DictReader(fh))
            assert all(r["query"] != "1" for r in srows) and len(srows) == 11, srows  # load + 9 queries + clean
            run_cmd(cli + ["test", "cohere", "--queries", "2,4,8,11", "--tag", "1cpu_2gb"], env)
            lim_paths = sorted(results_dir.glob(f"test_{DATASET}_1cpu_2gb_*.csv"))
            assert len(lim_paths) == 1, lim_paths
            with open(lim_paths[0], newline="") as fh:
                lrows = list(csv.DictReader(fh))
            assert [r["query"] for r in lrows if r["step"] == "exec"] == ["2", "4", "8", "11"], lrows
            assert all(r["profile"] == "1cpu_2gb" for r in lrows) and float(lrows[-1]["disk_mb"]) > 0
            run_cmd(cli + ["test", "cohere", "--queries", "99"], env, expect_code=2)
            print(f"  PASS: clean, load, exec on empty db (exit 1), db test (+ --skip-q1, --queries, --tag) -> {csv_paths[0].name}")
        except Exception:
            log_fh.flush()
            if server_log.exists():
                print("\n--- uvicorn server.log ---\n" + server_log.read_text(encoding="utf-8", errors="replace"))
            raise
        finally:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server_proc.kill()
            log_fh.close()

    print("\nALL E2E VALIDATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
