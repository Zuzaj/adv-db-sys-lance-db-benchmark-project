"""Self-contained E2E validation script for the LanceDB benchmark (all active goals, DDL, populate, check_setup, CSV schemas).

Creates a tiny synthetic dataset (512 float32 vectors x 16 dims, 20 test queries, exact cosine ground truth) in an
isolated temporary directory so ./data, ./db, and ./results are never touched. Runs:
  1. scripts/populate.py (DDL schema -> 50k-batch ingest -> IVF_PQ + BTree -> build.csv)
  2. scripts/check_setup.py --all-queries
  3. Live uvicorn server + `python -m lancedb_bench.cli` for Goals 1-7, 10-11, 13-14, 17 and exit-code-2 error cases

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

from lancedb_bench.results import BUILD_COLUMNS, SEARCH_COLUMNS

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
        train, _ = write_synthetic_dataset(data_dir)

        port = free_port()
        server_url = f"http://127.0.0.1:{port}"
        env = {
            **os.environ,
            "DATA_DIR": str(data_dir),
            "DB_URI": str(db_dir),
            "RESULTS_DIR": str(results_dir),
            "DATASET": DATASET,
            "SERVER_URL": server_url,
            "NPROBES_SETTINGS": "2,4,8",
            "NPROBES": "4",
            "REFINE_FACTOR": "5",
        }

        print("[1/4] Testing populate.py (DDL schema + ingest + index + build.csv)...")
        run_cmd([sys.executable, "scripts/populate.py", "--dataset", DATASET, "--partitions", "4", "--sub-vectors", "4"], env)
        with open(results_dir / "build.csv", newline="") as fh:
            reader = csv.DictReader(fh)
            assert reader.fieldnames == BUILD_COLUMNS, f"bad build.csv header: {reader.fieldnames}"
            rows = list(reader)
            assert len(rows) == 1
            r = rows[0]
            assert float(r["ingest_s"]) > 0 and float(r["index_s"]) > 0
            assert r["index_type"] == "IVF_PQ(p=4,pq=4)"
            assert float(r["db_mb"]) > 0 and float(r["index_mb"]) > 0 and float(r["peak_mem_mb"]) > 0
        print("  PASS: populate.py and 14-column build.csv")

        print("[2/4] Testing check_setup.py --all-queries...")
        run_cmd([sys.executable, "scripts/check_setup.py", "--dataset", DATASET, "--all-queries"], env)
        print("  PASS: check_setup.py --all-queries")

        print(f"[3/4] Starting uvicorn on {server_url} and testing all active CLI goals...")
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

            # Goal 1: client-timed benchmark
            out1 = run_cmd(cli + ["1", "20", "10"], env)
            assert len(out1.stdout.strip().splitlines()) == 3
            with open(results_dir / "search.csv", newline="") as fh:
                reader = csv.DictReader(fh)
                assert reader.fieldnames == SEARCH_COLUMNS, f"bad search.csv header: {reader.fieldnames}"
                srows = list(reader)
                assert len(srows) == 3
                for sr in srows:
                    assert float(sr["recall"]) > 0
                    assert float(sr["p50_ms"]) >= float(sr["db_p50_ms"]) > 0
            print("  PASS: Goal 1 (per-query client+DB timing & 14-column search.csv)")

            # Goal 2: stored-vector kNN
            lines2 = run_cmd(cli + ["2", "0", "5"], env).stdout.strip().splitlines()
            assert len(lines2) == 5
            ids2 = [int(x.split()[0]) for x in lines2]
            dists2 = [float(x.split()[1]) for x in lines2]
            assert 0 not in ids2 and dists2 == sorted(dists2)
            print("  PASS: Goal 2")

            # Goal 3: set per-member kNN
            lines3 = run_cmd(cli + ["3", "0,10,20", "4"], env).stdout.strip().splitlines()
            assert len(lines3) == 12
            for line in lines3:
                mid, nid, _ = line.split()
                assert int(mid) in {0, 10, 20} and int(nid) not in {0, 10, 20}
            print("  PASS: Goal 3")

            # Goal 4: set top-k deduplicated
            lines4 = run_cmd(cli + ["4", "0,10,20", "5"], env).stdout.strip().splitlines()
            assert len(lines4) == 5
            ids4 = [int(x.split()[0]) for x in lines4]
            dists4 = [float(x.split()[1]) for x in lines4]
            assert len(set(ids4)) == 5 and not (set(ids4) & {0, 10, 20}) and dists4 == sorted(dists4)
            print("  PASS: Goal 4")

            # Goal 5: radius search
            radius = dists2[-1]
            lines5 = run_cmd(cli + ["5", "0", f"{radius:.6f}"], env).stdout.strip().splitlines()
            assert len(lines5) >= 1
            for line in lines5:
                nid, d = int(line.split()[0]), float(line.split()[1])
                assert nid != 0 and d <= radius + 1e-6
            print("  PASS: Goal 5")

            # Goal 6: union count
            c6 = int(run_cmd(cli + ["6", "0,10,20", f"{radius:.6f}"], env).stdout.strip())
            assert c6 >= 0
            print(f"  PASS: Goal 6 (union count={c6})")

            # Goal 7: normalized midpoint kNN
            lines7 = run_cmd(cli + ["7", "0", "10", "5"], env).stdout.strip().splitlines()
            assert len(lines7) == 5
            ids7 = [int(x.split()[0]) for x in lines7]
            assert 0 not in ids7 and 10 not in ids7
            print("  PASS: Goal 7")

            # Goal 10: donut range search
            r_min = round(radius / 2, 6)
            lines10 = run_cmd(cli + ["10", "0", f"{r_min:.6f}", f"{radius:.6f}"], env).stdout.strip().splitlines()
            for line in lines10:
                nid, d = int(line.split()[0]), float(line.split()[1])
                assert nid != 0 and r_min - 1e-6 <= d <= radius + 1e-6
            print(f"  PASS: Goal 10 ({len(lines10)} hits in [{r_min}, {radius}])")

            # Goal 11: batch analytics
            parts11 = run_cmd(cli + ["11", "0,10,20", f"{radius:.6f}"], env).stdout.strip().split()
            assert len(parts11) == 5
            cnt11, mean11, med11, std11, var11 = int(parts11[0]), *(float(x) for x in parts11[1:])
            assert cnt11 >= 0 and abs(var11 - std11 * std11) < 1e-4
            print(f"  PASS: Goal 11 ({' '.join(parts11)})")

            # Goal 13: select vector
            vals13 = [float(x) for x in run_cmd(cli + ["13", "0"], env).stdout.strip().split()]
            assert len(vals13) == DIM and np.allclose(vals13, train[0], atol=1e-5)
            print("  PASS: Goal 13")

            # Goal 14: inclusive ID range count
            assert int(run_cmd(cli + ["14", "0", "99"], env).stdout.strip()) == 100
            assert int(run_cmd(cli + ["14", "10", "20"], env).stdout.strip()) == 11
            print("  PASS: Goal 14")

            # Goal 17: cosine distance
            d17 = float(run_cmd(cli + ["17", "0", "10"], env).stdout.strip())
            a, b = train[0].astype(np.float64), train[10].astype(np.float64)
            expected_d = 1.0 - float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
            assert abs(d17 - expected_d) < 1e-6, f"got {d17}, expected {expected_d}"
            print(f"  PASS: Goal 17 (cosine={d17:.8f})")

            print("[4/4] Testing error handling (exit code 2)...")
            bad_cases = [
                ["8", "0", "5"],          # dropped
                ["9", "0", "5"],          # dropped
                ["12", "0"],              # undefined
                ["15", "0"],              # TBD
                ["16", "512"],            # TBD
                ["2", "9999", "5"],       # out-of-range id
                ["2", "0", "101"],        # out-of-range k
                ["3", "0, 10", "4"],      # spaces in <ids>
                ["10", "0", "0.5", "0.2"],  # r_min > r_max
                ["14", "20", "10"],       # id_from > id_to
            ]
            for case in bad_cases:
                run_cmd(cli + case, env, expect_code=2)
            print(f"  PASS: all {len(bad_cases)} invalid/unavailable cases returned exit code 2")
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
